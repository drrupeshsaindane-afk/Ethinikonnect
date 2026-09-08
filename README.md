---
title: LTX-2.5 Video Generation
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 6.13.0
python_version: "3.12"
app_file: app.py
pinned: false
license: other
short_description: LTX-2.5 distilled — text/image-to-video with audio
models:
  - Lightricks/LTX-2.5-Diffusers
---

# LTX-2.5 · distilled two-stage

Text- and image-to-video with **synchronized audio**, from
[`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5) — a 22B distilled DiT with a
Gemma-4 12B text encoder, separate video and audio VAEs, and a vocoder.

This Space runs the **diffusers** conversion,
[`Lightricks/LTX-2.5-Diffusers`](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), whose model
card is the source of truth for the recipe below.

## The recipe

Two-stage distilled generation, 11 steps total:

1. **Stage 1** — `LTX2Pipeline` at **half** the target resolution, 8 steps on
   `DISTILLED_SIGMA_VALUES`, `output_type="latent"`.
2. **Upsample** — `LTX2LatentUpsamplePipeline`, ×2 spatial, no temporal.
3. **Stage 2** — 3 steps on `STAGE_2_DISTILLED_SIGMA_VALUES`, reseeded from the stage-1 video *and*
   audio latents at `noise_scale = STAGE_2_DISTILLED_SIGMA_VALUES[0]`; size taken from the latents.
4. **Decode** — the convolutional VAE, tiled, with audio finished by the pipeline's vocoder and
   muxed into the MP4 by `encode_video`.

Unguided throughout: distillation folds guidance into the weights, so `guidance_scale`, `stg_scale`,
`modality_scale` and friends are all zeroed explicitly in `app.py`. Leaving them at the pipeline's
defaults (which are the SFT values) adds extra transformer passes per step and noticeably degrades
the output. One `torch.Generator` threads through both stages so stage 2 continues stage 1's noise
stream.

## Prerequisites

**1. Accept the model license.** Both `Lightricks/LTX-2.5` and `Lightricks/LTX-2.5-Diffusers` are
gated (auto-approve — you just click through). Visit
https://huggingface.co/Lightricks/LTX-2.5-Diffusers and accept, otherwise `from_pretrained` returns
403 at startup.

**2. Set an `HF_TOKEN` secret** on the Space (Settings → Variables and secrets), from an account
that has accepted that license.

**3. GPU hardware.** The distilled DiT plus the Gemma-4 encoder is roughly 68 GB of weights — this
cannot run on CPU or on a small GPU tier. Use **ZeroGPU** (the `@spaces.GPU(size="xlarge")`
decorator in `app.py` targets it) or a comparable dedicated tier.

## Constraints worth knowing

| | |
|---|---|
| Resolution | width and height must be divisible by **64** (stage 1 halves each axis and must still land on the VAE's /32 grid) |
| Length | frames snap to the VAE's **8k+1** grid at 24 fps — 2 s → 49 frames |
| Steps | fixed at 8 + 3; the distilled sigma schedules are not step-count knobs |
| Dependencies | `diffusers` from git main (LTX-2.5 merged in [PR #14447](https://github.com/huggingface/diffusers/pull/14447), not yet in a PyPI release) — pinned to the merge commit in `requirements.txt` |

## Deploying

Either push directly:

```bash
# 1. Create the Space
hf repos create ltx-2.5-demo --type space --sdk gradio

# 2. Push these files to it
git remote add space https://huggingface.co/spaces/<your-username>/ltx-2.5-demo
git push space HEAD:main
```

…or run the included `.github/workflows/sync-to-hub.yml` workflow (Actions → *Sync to Hugging Face
Hub* → Run workflow), which mirrors this repo to the Space via
[`huggingface/hub-sync`](https://github.com/marketplace/actions/sync-github-to-hugging-face-hub) and
creates it if it doesn't exist. It needs an `HF_TOKEN` GitHub secret with write access, and the
`huggingface_repo_id` in that file changed to your username.

Then, in the Space's settings: select **ZeroGPU** hardware and add `HF_TOKEN` as a **secret** (the
model is gated, so the running Space needs its own token — the GitHub secret only covers deployment).

## Extensions not included here

Deliberately left out to keep the Space simple; all are in
[Lightricks' own Space](https://huggingface.co/spaces/Lightricks/LTX-2.5) if you want them:

- **Diffusion decoder** — `LTX2VideoDiffusionDecodePipeline` with Hub-fetched NATTEN kernels, higher
  decode quality at higher cost (needs `denormalize=False`, since `output_type="latent"` has already
  applied the latent statistics).
- **Prompt enhancement** — a separate Gemma-4 Space that rewrites prompts into LTX-style captions.
- **Auto length** — LTX-2.5's duration head picking the clip length from the prompt
  (`num_frames=None` + `max_seconds`).
- **AoTI-compiled DiT blocks** for lower latency.
