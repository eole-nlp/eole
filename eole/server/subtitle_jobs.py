"""Resumable per-language checkpoints for a single local workspace server."""

import asyncio
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from fastapi import HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from eole.api.subtitles import render_subtitles
from eole.predict.translation_utils import Term, TranslationRequest, check_placeholders, translation_prompt
from eole.server.model import is_audio_model, require_model
from eole.server.ui_subtitles import infer
from eole.server.ui_translation import LANGUAGE_CODES, translation_capabilities


class Cue(BaseModel):
    start: float = Field(ge=0, le=14400)
    end: float = Field(gt=0, le=14400)
    text: str = Field(min_length=1, max_length=2000)


class TranslationJob(BaseModel):
    model: str
    source: str = "auto"
    targets: list[str] = Field(min_length=1, max_length=128)
    segments: list[Cue] = Field(min_length=1, max_length=20000)
    glossary: list[Term] = Field(default_factory=list, max_length=100)
    batch_size: int = Field(default=8, ge=1, le=64)


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    pending.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def translated(job, outputs):
    return [dict(start=cue.start, end=cue.end, text=text) for cue, text in zip(job.segments, outputs, strict=True)]


def archive(folder, job, done):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as output:
        with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
            bundle.writestr("manifest.json", json.dumps(dict(model=job.model, source=job.source, completed=done)))
            original = [cue.model_dump() for cue in job.segments]
            bundle.writestr("original.json", json.dumps(original, ensure_ascii=False))
            for target in [None, *done]:
                if target is None:
                    cues, name = original, "original"
                else:
                    index = job.targets.index(target)
                    cues = translated(job, read(folder / f"{index}.json"))
                    name = "translations/" + LANGUAGE_CODES.get(target, f"target-{index}")
                for fmt in ("srt", "vtt"):
                    bundle.writestr(f"{name}.{fmt}", render_subtitles(cues, fmt))
    return FileResponse(output.name, filename="subtitles.zip", background=BackgroundTask(os.unlink, output.name))


def validate(server, job):
    model = require_model(server, job.model)
    caps = translation_capabilities(model)
    if is_audio_model(model) or caps["prompt_style"] != "instruction":
        raise HTTPException(422, "Choose an instruction translation model.")
    if job.source != "auto" and job.source not in caps["languages"]:
        raise HTTPException(422, "Unsupported source language.")
    job.targets = list(dict.fromkeys(t for t in job.targets if t != job.source))
    if not job.targets or not set(job.targets).issubset(caps["languages"]):
        raise HTTPException(422, "Choose supported targets different from the source.")
    try:
        render_subtitles([c.model_dump() for c in job.segments], "srt")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return model


async def batch(model, job, target, indices):
    limit, context = model.get_model_limits()
    request = TranslationRequest(
        model=job.model, text=job.segments[indices[0]].text, source=job.source, target=target, glossary=job.glossary
    )
    prompts = []
    for i in indices:
        prompt = translation_prompt(request, job.segments[i].text)
        prompt = model.apply_chat_template([dict(role="user", content=prompt)])
        if context and model.count_tokens(prompt, is_chat_prompt=True) > context:
            raise ValueError("Prompt exceeds model context. Shorten the cue or glossary.")
        prompts.append(prompt)
    outputs = await infer(
        model,
        prompts,
        dict(
            beam_size=1,
            n_best=1,
            top_k=1,
            top_p=0.0,
            max_length=min(512, limit),
            min_length=0,
            max_length_ratio=0,
            self_speculative_decoding=False,
        ),
    )
    if model.engine.output_limit_reached:
        raise ValueError("Model reached its output limit. Shorten long cues.")
    values = []
    for i, (text,) in zip(indices, outputs, strict=True):
        if not text.strip():
            raise ValueError("Empty translation.")
        check_placeholders(job.segments[i].text, text, i + 1)
        values.append(text.strip())
    return values


class SubtitleJobs:
    def __init__(self, server, workspace):
        self.server, self.workspace = server, workspace
        self.root = Path(os.getenv("EOLE_SUBTITLE_DIR", Path.home() / ".cache/eole/subtitles"))
        self.running = {}

    def folder(self, key):
        folder = self.root / key
        if len(key) != 32 or any(c not in "0123456789abcdef" for c in key) or not (folder / "job.json").is_file():
            raise HTTPException(404, "Unknown subtitle job.")
        return folder

    async def close(self):
        for _, stop in self.running.values():
            stop.set()
        await asyncio.gather(*(task for task, _ in self.running.values()), return_exceptions=True)

    def start(self, key, job):
        model = validate(self.server, job)
        if key in self.running or len(self.running) >= 4:
            raise HTTPException(409, "Job already active or queue full.")
        folder = self.root / key
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        write(folder / "job.json", job.model_dump())
        path = folder / "status.json"
        state = read(path) if path.exists() else dict(done=[], count=0)
        state.update(status="queued", errors={}, total=len(job.targets) * len(job.segments), current=None)
        write(path, state)
        stop = asyncio.Event()
        task = asyncio.create_task(self.run(key, model, job, stop, state))
        self.running[key] = task, stop
        return {"id": key}

    async def run(self, key, model, job, stop, state):
        folder = self.root / key
        path = folder / "status.json"
        try:
            # A crash can land between the language checkpoint and its status update.
            state["count"] = len(state["done"]) * len(job.segments)
            for i, target in enumerate(job.targets):
                checkpoint = folder / f"{i}.json"
                if target not in state["done"] and checkpoint.exists():
                    state["count"] += sum(bool(v) for v in read(checkpoint))
            async with self.workspace.track(job.model, "subtitle translation") as row:
                for index, target in enumerate(job.targets):
                    if target in state["done"]:
                        continue
                    dest = folder / f"{index}.json"
                    values = read(dest) if dest.exists() else [""] * len(job.segments)
                    order = sorted((i for i, v in enumerate(values) if not v), key=lambda i: len(job.segments[i].text))
                    state.update(current=target, status="running")
                    write(path, state)
                    try:
                        for start in range(0, len(order), job.batch_size):
                            async with self.workspace.lock:
                                if stop.is_set() or row["cancel"].is_set():
                                    state["status"] = "paused"
                                    return
                                await self.workspace.prepare(job.model, model, row, speculation="off")
                                row["status"] = "translating"
                                indices = order[start : start + job.batch_size]
                                texts = await batch(model, job, target, indices)
                            for i, text in zip(indices, texts, strict=True):
                                values[i] = text
                            await asyncio.to_thread(write, dest, values)
                            state["count"] += len(indices)
                            write(path, state)
                            await asyncio.sleep(0)
                        state["done"].append(target)
                    except (ValueError, HTTPException) as exc:
                        state["errors"][target] = str(exc)
                    write(path, state)
                state["status"] = "incomplete" if state["errors"] else "complete"
                row["status"] = state["status"]
        except Exception:
            logging.exception("Subtitle translation stopped")
            state["status"] = "error"
        finally:
            self.running.pop(key, None)
            state["current"] = None
            write(path, state)


def register_jobs(app, server, workspace):
    jobs = SubtitleJobs(server, workspace)
    app.state.subtitle_jobs = jobs
    base = "/ui/subtitles/jobs"

    @app.post(base)
    async def create(job: TranslationJob):
        return jobs.start(uuid4().hex, job)

    @app.get(base + "/{key}")
    async def status(key: str):
        folder = jobs.folder(key)
        path = folder / "status.json"
        state = read(path) if path.exists() else dict(status="queued", done=[], errors={})
        if key not in jobs.running and state["status"] in ("running", "queued"):
            state["status"] = "paused"
        return state

    @app.post(base + "/{key}/pause")
    async def pause(key: str):
        if key in jobs.running:
            jobs.running[key][1].set()
        return await status(key)

    @app.post(base + "/{key}/resume")
    async def resume(key: str):
        return jobs.start(key, TranslationJob(**read(jobs.folder(key) / "job.json")))

    @app.delete(base + "/{key}")
    async def remove(key: str):
        if key in jobs.running:
            raise HTTPException(409, "Pause this job before removing it.")
        shutil.rmtree(jobs.folder(key))
        return Response(status_code=204)

    @app.get(base + "/{key}/download")
    async def download(key: str):
        folder = jobs.folder(key)
        job = TranslationJob(**read(folder / "job.json"))
        return await asyncio.to_thread(archive, folder, job, (await status(key))["done"])
