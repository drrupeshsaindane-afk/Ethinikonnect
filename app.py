"""Gradio Space demo for Lightricks/LTX-2.5.

Loads the model with the generic `DiffusionPipeline` loader (trust_remote_code=True)
so this works with whatever custom pipeline class the model repo ships. The call to
the pipeline is built defensively by inspecting its __call__ signature, so it degrades
gracefully if the exact argument names differ from what's assumed here.
"""

import inspect
import os
import tempfile

import gradio as gr
import numpy as np
import spaces
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image

MODEL_ID = "Lightricks/LTX-2.5"
DTYPE = torch.bfloat16

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
            trust_remote_code=True,
        )
        _pipeline.to("cuda")
        vae = getattr(_pipeline, "vae", None)
        if vae is not None and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
    return _pipeline


def _extract_frames(output):
    """Different video pipelines expose frames under different attribute names."""
    for attr in ("frames", "videos", "images"):
        value = getattr(output, attr, None) if not isinstance(output, dict) else output.get(attr)
        if value is not None:
            return value[0]
    if isinstance(output, (list, tuple)):
        return output[0]
    raise gr.Error(
        "Could not find generated frames on the pipeline output. The LTX-2.5 pipeline's "
        "output format may differ from what this demo assumes -- check the model card."
    )


@spaces.GPU(duration=300)
def generate(
    prompt,
    negative_prompt,
    image,
    height,
    width,
    num_frames,
    fps,
    num_inference_steps,
    guidance_scale,
    seed,
):
    if not prompt or not prompt.strip():
        raise gr.Error("Please enter a text prompt describing the video you want to generate.")

    pipeline = get_pipeline()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device)
    seed = int(seed) if seed is not None and int(seed) >= 0 else int(np.random.randint(0, 2**31 - 1))
    generator = generator.manual_seed(seed)

    call_kwargs = {
        "prompt": prompt,
        "negative_prompt": negative_prompt or None,
        "height": int(height),
        "width": int(width),
        "num_frames": int(num_frames),
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "generator": generator,
    }
    if image is not None:
        pil_image = Image.fromarray(image).convert("RGB") if isinstance(image, np.ndarray) else image
        call_kwargs["image"] = pil_image

    params = inspect.signature(pipeline.__call__).parameters
    accepts_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not accepts_var_kwargs:
        dropped = [k for k in call_kwargs if k not in params]
        call_kwargs = {k: v for k, v in call_kwargs.items() if k in params}
        if "image" in dropped and image is not None:
            gr.Warning(
                "This pipeline's signature doesn't accept an 'image' argument -- "
                "generating text-to-video instead of image-to-video."
            )

    output = pipeline(**call_kwargs)
    frames = _extract_frames(output)

    out_path = os.path.join(tempfile.mkdtemp(), "ltx_2_5_output.mp4")
    export_to_video(frames, out_path, fps=int(fps))
    return out_path, seed


with gr.Blocks(title="LTX-2.5 Video Generation") as demo:
    gr.Markdown(
        """
        # 🎬 LTX-2.5 Video Generation Demo
        Generate short videos from a text prompt using
        [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5). Optionally provide a
        conditioning image to guide the first frame.

        ⚠️ Requires GPU hardware (ZeroGPU or a dedicated GPU tier) — this will not run on CPU.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Prompt",
                placeholder="A golden retriever running through a field of sunflowers at sunset, cinematic",
                lines=3,
            )
            negative_prompt = gr.Textbox(
                label="Negative prompt (optional)",
                placeholder="blurry, low quality, distorted",
                lines=2,
            )
            image = gr.Image(label="Conditioning image (optional, for image-to-video)", type="numpy")

            with gr.Accordion("Advanced settings", open=False):
                with gr.Row():
                    width = gr.Slider(256, 1280, value=768, step=32, label="Width")
                    height = gr.Slider(256, 1280, value=512, step=32, label="Height")
                with gr.Row():
                    num_frames = gr.Slider(9, 161, value=49, step=8, label="Number of frames")
                    fps = gr.Slider(8, 30, value=24, step=1, label="Output FPS")
                with gr.Row():
                    num_inference_steps = gr.Slider(10, 100, value=40, step=1, label="Inference steps")
                    guidance_scale = gr.Slider(1.0, 15.0, value=4.0, step=0.5, label="Guidance scale")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")

            generate_btn = gr.Button("Generate video", variant="primary")

        with gr.Column(scale=1):
            video_out = gr.Video(label="Generated video")
            used_seed = gr.Number(label="Seed used", interactive=False)

    generate_btn.click(
        fn=generate,
        inputs=[
            prompt,
            negative_prompt,
            image,
            height,
            width,
            num_frames,
            fps,
            num_inference_steps,
            guidance_scale,
            seed,
        ],
        outputs=[video_out, used_seed],
    )

    gr.Examples(
        examples=[
            ["A golden retriever running through a field of sunflowers at sunset, cinematic, warm light"],
            ["Aerial drone shot flying over a futuristic neon-lit city at night, rain reflecting lights"],
            ["A cup of coffee with steam rising, close-up, shallow depth of field, morning light"],
        ],
        inputs=[prompt],
    )

if __name__ == "__main__":
    demo.queue().launch()
