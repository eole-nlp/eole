# Eole Workspace

Chat with text and images, translate documents, extract Markdown from scans and
PDFs, or ask questions over your document collection. The workspace runs in
your browser and comes with the Eole server.

![Eole workspace with chat, translation, OCR, knowledge, and benchmarking](../../../recipes/ui/images/workspace.jpg)

## On your own GPU

- [Start from a source checkout](../../../recipes/ui/README.md#start-with-qwen38-int4)
  with the Qwen3.8 INT4 checkpoint.
- [Start from Docker](../../docker.md#quick-start-run-the-workspace-locally)
  with a compatible NVIDIA driver, the NVIDIA Container Toolkit, and a
  converted checkpoint in your model directory.

## On RunPod

The [RunPod quickstart](../../../recipes/runpod/README.md#get-started) sets up
the authenticated workspace for chat, transcription, subtitle translation and OCR. It walks through the
password secret and the 250 GB model volume before you launch the template.

## What to try

| Task | Guide |
| --- | --- |
| Chat with an image, or compare inference speed on your hardware | [Chat and benchmarking](../../../recipes/ui/README.md#workspace-features) |
| Generate and review video subtitles | [Subtitle workspace](../../../recipes/ui/README.md#video-subtitles) |
| Translate documents or subtitles with your own terminology | [Hy-MT2 translation workspace](../../../recipes/translation/README.md) |
| Turn PDFs and scans into Markdown | [Documents and OCR](../../../recipes/ui/README.md#documents-pdf-and-image-ocr) |
| Ask questions over a document collection | [Knowledge and RAG](../../../recipes/rag/README.md) |

Use the [model and hardware guide](../../model-compatibility.md) to choose models
and review hardware requirements. The [server guide](../../../recipes/server/README.md)
covers the APIs behind the workspace.
