"""LTX-2.5 distilled — text/image-to-video with synchronized audio, on ZeroGPU.

Two-stage distilled recipe, following the snippets on
https://huggingface.co/Lightricks/LTX-2.5-Diffusers:

  1. stage 1   `LTX2Pipeline(sigmas=DISTILLED_SIGMA_VALUES, output_type="latent")` at HALF the
               target resolution (8 steps).
  2. upsample  `LTX2LatentUpsamplePipeline` — x2 spatial, no temporal.
  3. stage 2   3 steps on `STAGE_2_DISTILLED_SIGMA_VALUES`, reseeded from the stage-1 video AND
               audio latents at `noise_scale = STAGE_2_DISTILLED_SIGMA_VALUES[0]`; the size comes
               from the upsampled latents.
  4. decode    the convolutional VAE (tiled), with the audio finished by the pipeline's vocoder.

Two details that are load-bearing and easy to get wrong:

* **Guidance must be off everywhere.** The merged pipeline's guidance defaults are the SFT values
  and are gated independently of `guidance_scale` — `stg_scale` and `modality_scale` each add an
  extra transformer pass per step. The distilled model is a single plain forward, so every knob is
  zeroed explicitly below; leaving the defaults badly degrades output.
* **One generator for the whole call.** A single `torch.Generator` threads through both stages so
  stage 2 continues the noise stream instead of repeating stage 1's draw.
"""

import os

# ZeroGPU's MIG slice trips an NVML assert in torch's native caching allocator
# ("NVML_SUCCESS == r INTERNAL ASSERT FAILED"); cudaMallocAsync is NVML-safe. Must be set before
# torch initializes its allocator. torch 2.9 renamed the variable and warns on the old name.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

import random
import tempfile

import gradio as gr
import PIL.Image
import spaces
import torch
from huggingface_hub import snapshot_download

from diffusers import (
    LTX2ImageToVideoPipeline,
    LTX2LatentUpsamplePipeline,
    LTX2Pipeline,
)
from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
from diffusers.pipelines.ltx2.utils import (
    DEFAULT_NEGATIVE_PROMPT,
    DISTILLED_SIGMA_VALUES,
    STAGE_2_DISTILLED_SIGMA_VALUES,
)
from diffusers.utils import encode_video

# Gated (auto-approve): the token below must have accepted the license or `from_pretrained` 403s.
MODEL_ID = os.environ.get("LTX25_MODEL_ID", "Lightricks/LTX-2.5-Diffusers")
HF_TOKEN = os.environ.get("HF_TOKEN")

FRAME_RATE = 24.0
MAX_SEED = 2**31 - 1
MIN_SIDE, MAX_SIDE = 512, 1536
I2V_SHORT_SIDE = 832

# Exported constants, already trimmed of the reference's trailing 0.0 (`set_timesteps(sigmas=...)`
# appends its own terminal zero). The non-uniform spacing is deliberate.
STAGE_1_SIGMAS = DISTILLED_SIGMA_VALUES
STAGE_2_SIGMAS = STAGE_2_DISTILLED_SIGMA_VALUES

# See the module docstring: the distilled model is unguided, and each of these defaults to an SFT
# value that would silently add transformer passes and degrade the result.
UNGUIDED = dict(
    guidance_scale=1.0,
    audio_guidance_scale=1.0,
    stg_scale=0.0,
    audio_stg_scale=0.0,
    modality_scale=1.0,
    audio_modality_scale=1.0,
    guidance_rescale=0.0,
    audio_guidance_rescale=0.0,
    spatio_temporal_guidance_blocks=None,
)


def frames_from_duration(seconds: float) -> int:
    """Snap a duration to the VAE's 8k+1 frame grid at 24 fps (2 s -> 49 frames)."""
    return max(25, int(round(float(seconds) * FRAME_RATE)) // 8 * 8 + 1)


def dims_for_image(image_w: int, image_h: int) -> tuple[int, int]:
    """Closest valid (height, width) for an uploaded image: smaller side pinned at
    ``I2V_SHORT_SIDE``, longer side aspect-matched on the two-stage /64 grid."""
    if image_w >= image_h:
        height = I2V_SHORT_SIDE
        width = min(MAX_SIDE, max(I2V_SHORT_SIDE, round(I2V_SHORT_SIDE * image_w / image_h / 64) * 64))
    else:
        width = I2V_SHORT_SIDE
        height = min(MAX_SIDE, max(I2V_SHORT_SIDE, round(I2V_SHORT_SIDE * image_h / image_w / 64) * 64))
    return height, width


def load_conditioning_image(path: str, width: int, height: int) -> PIL.Image.Image:
    """Cover-resize and center-crop to exactly ``width`` x ``height``, so the pipeline's own resize
    is an identity and never distorts the aspect ratio. The training-matched H.264 re-compression
    lives in the pipeline itself (`image_crf`, auto-resolved to 18 for LTX-2.5)."""
    img = PIL.Image.open(path).convert("RGB")
    scale = max(width / img.width, height / img.height)
    img = img.resize((round(img.width * scale), round(img.height * scale)), PIL.Image.LANCZOS)
    left, top = (img.width - width) // 2, (img.height - height) // 2
    return img.crop((left, top, left + width, top + height))


print(f"[ltx25] loading {MODEL_ID} (22B DiT + Gemma-4 encoder + conv VAE + audio)...", flush=True)

# Module scope + .to("cuda") is the ZeroGPU pattern: weights placed on cuda at import are packed to
# disk by the backend and streamed into VRAM on the first @spaces.GPU entry. Loading inside the
# decorated call instead spends the whole allocation on ~60 GB of I/O; leaving them on the CPU gets
# the container OOM-killed.
#
# Snapshot first, without `transformer_full/` (the SFT DiT). `from_pretrained` builds its allow
# patterns from every model-like file in the repo rather than from `model_index.json`, so it would
# pull BOTH DiTs — 76 GB of transformer instead of 38 — and fill the disk.
MODEL_DIR = snapshot_download(
    MODEL_ID, ignore_patterns=["transformer_full/*"], token=HF_TOKEN, max_workers=8
)

pipe = LTX2Pipeline.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)

# ltx-2.3-spatial-upscaler-x2, shipped in the model repo. There is no 2.5-era upscaler; the
# distilled two-stage recipe requires this one.
latent_upsampler = LTX2LatentUpsamplerModel.from_pretrained(
    MODEL_DIR, subfolder="latent_upsampler", dtype=torch.bfloat16
)

pipe.to("cuda")
latent_upsampler.to("cuda")

# Stage 2 decodes at double the stage-1 resolution; untiled that asks for >100 GB at the larger
# sizes offered below.
pipe.vae.enable_tiling()

AUDIO_SR = pipe.vocoder.config.output_sampling_rate

# Both auxiliary pipelines wrap the SAME already-loaded component objects — no second copy of the
# 22B transformer or the 12B text encoder.
upsample_pipe = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=latent_upsampler)
pipe_i2v = LTX2ImageToVideoPipeline(
    scheduler=pipe.scheduler,
    vae=pipe.vae,
    audio_vae=pipe.audio_vae,
    text_encoder=pipe.text_encoder,
    tokenizer=pipe.tokenizer,
    connectors=pipe.connectors,
    transformer=pipe.transformer,
    vocoder=pipe.vocoder,
    processor=getattr(pipe, "processor", None),
    prompt_enhancer=getattr(pipe, "prompt_enhancer", None),
    duration_head=getattr(pipe, "duration_head", None),
)

print(f"[ltx25] ready — t2v + i2v (audio_sr={AUDIO_SR})", flush=True)


def _duration(prompt, image_path, height, width, num_frames, seed, *args) -> int:
    """Estimate rather than a flat ceiling: ZeroGPU checks the *requested* duration against the
    visitor's remaining quota (and `size="xlarge"` doubles the request), so a fixed maximum locks
    out anyone with a partly-spent quota, while a smaller request also ranks higher in the queue.
    Stage 2 dominates — 4x stage 1's tokens for 3 of the 11 steps."""
    px = int(height) * int(width) * int(num_frames)
    return int(min(400, max(60, 38 + px / 1_500_000)))


@spaces.GPU(duration=_duration, size="xlarge")
def generate(prompt, image_path, height, width, num_frames, seed,
             progress=gr.Progress(track_tqdm=True)):
    """Two-stage distilled generation: 8 steps at half resolution, x2 latent upsample, 3 steps at
    full resolution, then a tiled conv decode. ``image_path``, when given, conditions frame 0."""
    height, width, num_frames = int(height), int(width), int(num_frames)
    if height % 64 or width % 64:
        # Stage 1 halves each axis and must still land on the VAE's /32 spatial grid.
        raise gr.Error(f"Two-stage needs height and width divisible by 64 (got {height}x{width}).")

    active = pipe_i2v if image_path else pipe
    generator = torch.Generator("cuda").manual_seed(int(seed))

    shared = dict(
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        frame_rate=FRAME_RATE,
        generator=generator,
        return_dict=False,
        **UNGUIDED,
    )
    if image_path:
        shared["image"] = load_conditioning_image(image_path, width, height)

    print(f"[gen] stage 1 @ {width // 2}x{height // 2}, frames={num_frames}", flush=True)
    s1_latents, s1_audio_latents = active(
        height=height // 2, width=width // 2, num_frames=num_frames,
        sigmas=STAGE_1_SIGMAS, output_type="latent", **shared
    )

    # output_type="latent" returns DEnormalized latents, which is exactly what the upsampler expects
    # (`latents_normalized=False` is its default), so nothing is rescaled in between.
    print("[gen] x2 latent upsample", flush=True)
    up_latents = upsample_pipe(latents=s1_latents, output_type="latent", return_dict=False)[0]

    # noise_scale == STAGE_2_SIGMAS[0] reproduces the reference's
    # `noised = noise_scale * noise + (1 - noise_scale) * latents` at the stage-2 entry sigma.
    # No height/width: stage 2 takes its size from the upsampled latents.
    print(f"[gen] stage 2 @ {width}x{height}x{num_frames}", flush=True)
    video, audio = active(
        num_frames=num_frames,
        sigmas=STAGE_2_SIGMAS,
        latents=up_latents,
        audio_latents=s1_audio_latents,
        noise_scale=STAGE_2_SIGMAS[0],
        # "np", not "pt": encode_video hands frames to PyAV, which rejects a float torch tensor.
        output_type="np",
        **shared,
    )

    # A unique path per call: handlers run concurrently on ZeroGPU, so a fixed filename would let
    # two requests clobber each other's output.
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as fh:
        path = fh.name
    audio_kwargs = {}
    if audio is not None:
        audio_kwargs = dict(audio=audio[0].float().cpu(), audio_sample_rate=AUDIO_SR)
    encode_video(video[0], fps=FRAME_RATE, output_path=path, **audio_kwargs)
    return path


def run(prompt, image_path, height, width, duration_s, seed, randomize_seed):
    """CPU step (validation, seed, frame grid) before the GPU is acquired."""
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a prompt.")
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    num_frames = frames_from_duration(duration_s)
    video = generate(prompt.strip(), image_path, height, width, num_frames, seed)
    return video, seed, f"{num_frames} frames ({num_frames / FRAME_RATE:.2f}s)"


INTRO = """# 🎬 LTX-2.5 · distilled

Text- and image-to-video with **synchronized audio**, from
[`Lightricks/LTX-2.5`](https://huggingface.co/Lightricks/LTX-2.5)
([diffusers weights](https://huggingface.co/Lightricks/LTX-2.5-Diffusers)).

22B distilled DiT, two-stage: 8 steps at half resolution → x2 latent upsample → 3 steps at full
resolution. No CFG — distillation folds guidance into the weights.
"""

EXAMPLES = [
    ["A red fox trots through a snowy pine forest at golden hour, camera tracking alongside, paws "
     "crunching in the snow"],
    ["Waves crash against dark rocks at sunset, sea spray catching the light, gulls calling "
     "overhead"],
    ["A barista pours steamed milk into a flat white, close-up, the crema swirling into a rosetta, "
     "quiet café ambience"],
]

with gr.Blocks(title="LTX-2.5 distilled") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            image = gr.Image(label="Input image (optional → image-to-video)", type="filepath")
            prompt = gr.Textbox(label="Prompt", lines=4)
            with gr.Accordion("Settings", open=False):
                with gr.Row():
                    width = gr.Slider(MIN_SIDE, MAX_SIDE, value=832, step=64, label="Width (final)")
                    height = gr.Slider(MIN_SIDE, MAX_SIDE, value=1472, step=64, label="Height (final)")
                duration = gr.Slider(
                    1.0, 5.0, value=2.0, step=0.5, label="Duration (seconds, 24 fps)",
                    info="Snapped to the VAE's frame grid (8k+1 frames).",
                )
                gr.Number(
                    value=11, interactive=False, precision=0,
                    label="Steps (fixed: 8 in stage 1 + 3 in stage 2)",
                )
                with gr.Row():
                    seed = gr.Slider(0, MAX_SEED, value=42, step=1, label="Seed")
                    randomize_seed = gr.Checkbox(value=True, label="Randomize seed")
            go = gr.Button("Generate", variant="primary")
        with gr.Column():
            out_video = gr.Video(label="Result (with audio)", autoplay=True)
            used_seed = gr.Number(label="Seed used", interactive=False)
            used_length = gr.Textbox(label="Length generated", interactive=False)

    def set_dims_from_image(path):
        """Snap the size sliders to the closest valid resolution for the uploaded image. Bound to
        `.upload` rather than `.change` so programmatic image changes never race it."""
        if not path:
            return gr.update(), gr.update()
        with PIL.Image.open(path) as im:
            h, w = dims_for_image(*im.size)
        return h, w

    image.upload(set_dims_from_image, inputs=image, outputs=[height, width])
    image.clear(lambda: (1472, 832), outputs=[height, width])

    go.click(
        run,
        [prompt, image, height, width, duration, seed, randomize_seed],
        [out_video, used_seed, used_length],
    )

    # Not cached: ZeroGPU has no GPU attached at startup, and caching these would spend real quota.
    gr.Examples(examples=EXAMPLES, inputs=[prompt], cache_examples=False)

if __name__ == "__main__":
    demo.launch()
