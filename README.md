---
title: LTX 2.5 Video Generation Demo
emoji: 🎬
colorFrom: purple
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
license: other
short_description: Text/Image-to-video demo powered by Lightricks LTX-2.5
---

# LTX-2.5 Video Generation Demo

A Gradio Space for [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), generating short videos
from a text prompt (and, optionally, a conditioning image) using the `diffusers` library.

## Hardware requirements

LTX-2.5 is a large diffusion-transformer video model and **will not run on the free CPU tier**.
Run this Space on GPU hardware:

- **ZeroGPU** (recommended for a free/community Space — the `@spaces.GPU` decorator in `app.py`
  already targets it), or
- A dedicated GPU hardware tier (A10G / A100) with enough VRAM for the model weights + VAE.

## How it works

- `app.py` loads the pipeline with `diffusers.DiffusionPipeline.from_pretrained("Lightricks/LTX-2.5", trust_remote_code=True)`.
  Using the generic `DiffusionPipeline` loader (rather than hardcoding a pipeline class name) lets the
  Space pick up whatever custom pipeline class the model repo ships, without this code going stale if
  the class name changes upstream.
- The call to the pipeline is built defensively: it inspects `pipeline.__call__`'s signature and only
  passes the arguments (prompt, negative prompt, image, resolution, frame count, steps, guidance,
  generator) that the pipeline actually accepts, so unexpected signature differences degrade gracefully
  instead of crashing.
- Output frames are exported to an MP4 with `diffusers.utils.export_to_video`.

## Important note on accuracy

This Space was built without live network access to `huggingface.co` (fetching the live LTX-2.5 model
card and the `new-space/agents.md` guide was blocked in the build environment), so the exact call
signature, resolution/frame-count limits, and VRAM requirements of `Lightricks/LTX-2.5` could not be
verified against the live model card at build time. The defensive signature-inspection in `app.py` is
meant to absorb small API differences, but if the model repo uses different argument names entirely
(e.g. a different name for the conditioning image, or a fundamentally different pipeline interface),
you'll need to adjust `generate()` in `app.py` to match. Check the model card on
https://huggingface.co/Lightricks/LTX-2.5 for the authoritative usage snippet before relying on this
demo in production.

## Local development

```bash
pip install -r requirements.txt
python app.py
```

## Files

- `app.py` — Gradio app and inference logic
- `requirements.txt` — Python dependencies
- `packages.txt` — apt packages (ffmpeg, for video muxing)
