from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from eole.training.worker import _build_model_trainer


def test_compiled_checkpoint_loads_without_compile(tmp_path):
    training = SimpleNamespace(
        model_path=str(tmp_path),
        keep_checkpoint=1,
        save_format="safetensors",
        torch_compile=True,
        freeze_encoder=False,
        freeze_decoder=False,
    )
    config = SimpleNamespace(
        training=training, model=SimpleNamespace(share_embeddings=False, share_decoder_embeddings=False)
    )
    context = SimpleNamespace(config=config, vocabs={}, metadata=None, transforms=None)
    model = torch.nn.Linear(2, 1)
    optim = torch.optim.Adam(model.parameters())
    compile_model = torch.compile
    with (
        patch("eole.training.worker.Optimizer.from_config", return_value=optim),
        patch("eole.training.worker.build_trainer") as build,
        patch("torch.compile", side_effect=lambda module, **kw: compile_model(module, backend="eager", **kw)),
        torch._dynamo.config.patch(cache_size_limit=16),
    ):
        _build_model_trainer(context, -1, model)
        compiled = build.call_args.args[2]
        saver = build.call_args.kwargs["model_saver"]
        compiled(torch.ones(1, 2)).sum().backward()
        optim.step()

    saver.step_dir = "step_1"
    (tmp_path / saver.step_dir).mkdir()
    saver._save_weights(saver._maybe_lora(saver.model))
    saver._save_optimizer()

    restored = torch.nn.Linear(2, 1)
    restored.load_state_dict(load_file(str(tmp_path / saver.step_dir / "model.00.safetensors")))
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
    resumed = torch.optim.Adam(restored.parameters())
    resumed.load_state_dict(torch.load(tmp_path / saver.step_dir / "optimizer.pt", weights_only=True))
    torch.testing.assert_close(resumed.state_dict(), optim.state_dict())
