"""Long-form workspace transcription with bounded, local demuxing."""

import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from eole.api.subtitles import render_subtitles
from eole.server.media_fetch import LIMIT
from eole.server.model import is_audio_model, require_model


async def run_child(command, timeout, data=None, output=asyncio.subprocess.DEVNULL, *, env=None):
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=output, stderr=asyncio.subprocess.DEVNULL, env=env
        )
    except FileNotFoundError as exc:
        raise HTTPException(503, "Install FFmpeg on the workspace host.") from exc
    try:
        await asyncio.wait_for(process.communicate(data), timeout)
    except asyncio.TimeoutError as exc:
        raise HTTPException(504, "Media processing timed out.") from exc
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        raise HTTPException(422, "Could not read media. Check the audio track, URL, size and yt-dlp installation.")


async def remote(request: Request):
    if os.getenv("EOLE_MEDIA_URLS") != "1":
        raise HTTPException(403, "Set EOLE_MEDIA_URLS=1 on a trusted workspace to import URLs.")
    url = request.headers.get("x-media-url", "")
    folder = TemporaryDirectory()
    path = Path(folder.name) / "media"
    try:
        # Do not pass gateway credentials, cloud secrets or Hub tokens to URL extractors.
        allowed = ("PATH", "LD_LIBRARY_PATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "SYSTEMROOT", "LANG")
        env = {name: os.environ[name] for name in allowed if name in os.environ}
        env["HOME"] = folder.name
        with path.open("wb") as stream:
            await run_child(
                [sys.executable, "-I", str(Path(__file__).with_name("media_fetch.py"))],
                600,
                url.encode(),
                stream,
                env=env,
            )
        return FileResponse(path, media_type="application/octet-stream", background=BackgroundTask(folder.cleanup))
    except BaseException:
        folder.cleanup()
        raise


def speech_defaults(model):
    """Recognize converted Cohere checkpoints before the first lazy load."""
    identity = f"{getattr(model, 'model_id', '')} {os.path.expandvars(str(getattr(model, 'model_path', '')))}"
    identity = identity.lower().replace("_", "-")
    config = getattr(getattr(model, "engine", None), "config", None)
    architecture = getattr(getattr(config, "model", None), "architecture", None)
    cohere = architecture == "cohere_asr_v2" if architecture else "cohere-transcribe" in identity
    return {"nano": cohere and "nano" in identity, "words": cohere}


async def upload(request, folder):
    source = folder / "input"
    size = 0
    with source.open("wb") as output:
        async for part in request.stream():
            size += len(part)
            if size > LIMIT:
                raise HTTPException(413, "Upload at most 1 GiB.")
            await asyncio.to_thread(output.write, part)
    if not size:
        raise HTTPException(422, "Upload a nonempty media file.")
    return source


async def decode(source, rate):
    audio = source.with_suffix(".f32")
    await run_child(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm,avi,mpeg,mpegts,mp3,wav,flac,ogg,aac,asf",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-t",
            "14401",
            "-f",
            "f32le",
            str(audio),
        ],
        600,
    )
    if not 0 < audio.stat().st_size <= 14400 * rate * 4:
        raise HTTPException(422, "Expected up to four hours of audio.")
    return audio


async def infer(model, inputs, settings):
    task = asyncio.create_task(model.infer_async(inputs, settings=settings))
    try:
        _, predictions = await asyncio.shield(task)
        return predictions
    finally:
        if not task.done():
            await asyncio.shield(task)


def register_subtitles(app, server, workspace):
    app.post("/ui/subtitles/import")(remote)

    @app.post("/ui/subtitles/transcribe")
    async def transcribe(
        request: Request, model: str, language: str = "", vad: str = "none", words: bool | None = None
    ):
        import torch

        speech = require_model(server, model)
        if not is_audio_model(speech) or vad not in ("none", "chunk_skip", "segment"):
            raise HTTPException(422, "Choose an audio model and valid VAD mode.")
        with TemporaryDirectory() as folder:
            source = await upload(request, Path(folder))
            async with workspace.track(model, "subtitles") as row, workspace.lock:
                await workspace.prepare(model, speech, row)
                rate = speech.engine.predictor.sample_rate
                if words is None:
                    words = speech_defaults(speech)["words"]
                audio = await decode(source, rate)
                row["status"] = "transcribing"
                samples = torch.from_file(str(audio), size=audio.stat().st_size // 4)
                settings = dict(timestamps="both" if words else "segment", task="transcribe", n_best=1, vad_mode=vad)
                if language:
                    settings["language"] = language
                try:
                    segments, timings = [], []
                    step = rate * 300
                    for start in range(0, len(samples), step):
                        if row["cancel"].is_set() or await request.is_disconnected():
                            raise HTTPException(499, "Cancelled")
                        result = await infer(speech, [samples[start : start + step]], settings)
                        data = json.loads(result[0][0])
                        for target, items in (
                            (segments, data["segments"] if words else data),
                            (timings, data["words"] if words else []),
                        ):
                            boundary = min(start + step, len(samples)) / rate
                            for cue in items:
                                begin = start / rate + cue["start"]
                                end = min(start / rate + cue["end"], boundary)
                                if round(begin * 1000) >= round(end * 1000):
                                    # A recognizer can emit trailing text against padded silence.
                                    if target is segments and segments and cue["text"].strip():
                                        target[-1]["text"] += " " + cue["text"].strip()
                                    continue
                                target.append(
                                    dict(
                                        text=cue["text"],
                                        start=begin,
                                        end=end,
                                    )
                                )
                    render_subtitles(segments, "srt")
                except ValueError as exc:
                    row["status"] = "error"
                    raise HTTPException(422, str(exc)) from exc
                row["status"] = "complete"
                return dict(segments=segments, words=timings)
