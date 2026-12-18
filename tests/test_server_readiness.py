"""Exercise the readiness probe without loading model weights."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import yaml

from eole.server.app import create_app


def config_file(tmp_path, *models, policy=None):
    path = tmp_path / "server.yaml"
    path.write_text(
        yaml.safe_dump({"models_root": str(tmp_path), "model_policy": policy, "models": list(models)}),
        encoding="utf-8",
    )
    return path


def test_preloaded_model_is_ready_and_unload_keeps_health_alive(tmp_path):
    path = config_file(tmp_path, {"id": "chat", "path": str(tmp_path), "preload": True, "warmup": True})
    engine = SimpleNamespace(continuous=None, terminate=Mock())

    def retrieve(model):
        model.local_path = model.model_path

    with (
        patch("eole.server.model.Model.maybe_retrieve_model", retrieve),
        patch("eole.server.model.InferenceEnginePY", return_value=engine),
        patch("eole.server.model.Model.warmup") as warmup,
        TestClient(create_app(path)) as client,
    ):
        warmup.assert_called_once()
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "models": [{"id": "chat", "status": "ready", "required": True}]}

        assert client.post("/unload_model", params={"model_id": "chat"}).status_code == 200
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json() == {
            "status": "not_ready",
            "models": [{"id": "chat", "status": "unavailable", "required": True}],
        }
        health = client.get("/health")
        assert health.status_code == 200 and health.json() == {"status": "ok"}
        engine.terminate.assert_called_once()
        warmup.assert_called_once()


def test_lazy_workspace_is_ready_without_loading_a_model(tmp_path):
    path = config_file(tmp_path, {"id": "translate", "path": str(tmp_path)}, policy="single")
    with patch("eole.server.model.Model.load", side_effect=AssertionError("probe loaded a model")):
        with TestClient(create_app(path)) as client:
            response = client.get("/ready")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "models": [{"id": "translate", "status": "on_demand", "required": False}],
    }


def test_switchable_preload_can_be_unloaded_without_blocking_readiness(tmp_path):
    path = config_file(
        tmp_path,
        {"id": "chat", "path": str(tmp_path), "preload": True},
        {"id": "translate", "path": str(tmp_path)},
        policy="single",
    )

    def load(model):
        model.engine = SimpleNamespace(continuous=None, terminate=Mock())
        model.loaded = True

    with patch("eole.server.model.Model.load", load):
        with TestClient(create_app(path)) as client:
            assert client.post("/unload_model", params={"model_id": "chat"}).status_code == 200
            response = client.get("/ready")
    assert response.status_code == 200
    assert {model["status"] for model in response.json()["models"]} == {"on_demand"}


def test_preloaded_continuous_worker_failure_makes_server_unready(tmp_path):
    path = config_file(tmp_path, {"id": "chat", "path": str(tmp_path), "preload": True})
    worker = SimpleNamespace(error=None, stopping=Event())

    def load(model):
        model.engine = SimpleNamespace(continuous=worker, terminate=Mock())
        model.loaded = True

    with patch("eole.server.model.Model.load", load):
        with TestClient(create_app(path)) as client:
            assert client.get("/ready").status_code == 200
            worker.error = RuntimeError("internal detail")
            response = client.get("/ready")
            assert response.status_code == 503
            assert response.json()["models"][0]["status"] == "unavailable"
            assert "internal detail" not in response.text
