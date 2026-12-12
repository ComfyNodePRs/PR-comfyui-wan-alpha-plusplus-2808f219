from collections.abc import Iterable, Iterator
import math
from pathlib import Path
import shutil
import subprocess
from types import ModuleType

import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import folder_paths
import node_helpers
from comfy_api.latest import io, ui

from .define import define
from .schema_define_helper import SchemaDefineHelper

RgbaVae = tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module | None]


def load_vae_implementation() -> ModuleType:
    from .wan_alpha import vae_it2v
    return vae_it2v


def select_weights(weights: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)}


class LoadWanAlphaPlusPlusVAE(io.ComfyNode):
    """Load the base Wan VAE and the RGBA checkpoint."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LoadWanAlphaPlusPlusVAE",
            display_name="Load Wan-Alpha++ VAE",
            description="Load the base Wan VAE and the RGBA checkpoint.",
            category=define.category,
            inputs=[
                io.Combo.Input("base_vae", options=folder_paths.get_filename_list("vae")),
                io.Combo.Input("rgba_checkpoint", options=folder_paths.get_filename_list("vae")),
            ],
            outputs=[SchemaDefineHelper.rgba_vae_output()],
        )

    @classmethod
    def execute(cls, base_vae: str, rgba_checkpoint: str) -> io.NodeOutput:
        implementation = load_vae_implementation()
        base_path = folder_paths.get_full_path_or_raise("vae", base_vae)
        base_weights = {key: tensor.float() for key, tensor in comfy.utils.load_torch_file(base_path).items()}
        weights = comfy.utils.load_torch_file(
            folder_paths.get_full_path_or_raise("vae", rgba_checkpoint), safe_load=True
        )
        with torch.device("meta"):
            rgb = implementation.WanVAE_(dim=96, z_dim=16, temperal_downsample=[False, True, True])
            alpha = implementation.WanVAE_(dim=96, z_dim=16, temperal_downsample=[False, True, True])
            rgb.middle = implementation.Mapping(768, 16, mid_dim=384)
            del alpha.encoder, alpha.conv1
        mapping = {f"middle.{key}": tensor.float() for key, tensor in select_weights(weights, "middle.").items()}
        rgb.load_state_dict(base_weights | mapping, assign=True)
        alpha.load_state_dict({key: base_weights[key].clone() for key in alpha.state_dict()}, assign=True)
        for model, prefix in ((rgb, "vae_fgr."), (alpha, "vae_pha.")):
            decoder = select_weights(weights, prefix + "decoder.")
            if not decoder:
                raise ValueError(f"Missing {prefix}decoder weights in {rgba_checkpoint}")
            lora = {key: tensor.float() for key, tensor in decoder.items() if ".lora_" in key}
            implementation.load_decoder_lora(model.decoder, lora)
            model.eval().requires_grad_(False)
        ffn_weights = select_weights(weights, "alpha_ffn.")
        ffn = implementation.AlphaFFN().eval().requires_grad_(False) if ffn_weights else None
        if ffn is not None:
            ffn.load_state_dict(ffn_weights)
        return io.NodeOutput((rgb, alpha, ffn))


class WanAlphaPlusPlusConditioning(io.ComfyNode):
    """Encode the first RGBA frame into concat conditioning and an empty latent."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WanAlphaPlusPlusConditioning",
            display_name="Wan-Alpha++ RGBA Conditioning",
            description="Encode the first RGBA frame into concat conditioning and an empty latent.",
            category=define.category,
            inputs=[
                SchemaDefineHelper.rgba_vae_input(),
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Image.Input("image"),
                io.Mask.Input("mask"),
                io.Int.Input("width", default=832, min=32, max=2048, step=16),
                io.Int.Input("height", default=480, min=32, max=2048, step=16),
                io.Int.Input("frames", default=49, min=5, max=129, step=4),
            ],
            outputs=[
                io.Conditioning.Output(id="positive", display_name="positive"),
                io.Conditioning.Output(id="negative", display_name="negative"),
                io.Latent.Output(id="latent", display_name="latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        rgba_vae: RgbaVae,
        positive: list,
        negative: list,
        image: torch.Tensor,
        mask: torch.Tensor,
        width: int,
        height: int,
        frames: int,
    ) -> io.NodeOutput:
        if width % 16 or height % 16 or (frames - 1) % 4:
            raise ValueError("Use dimensions divisible by 16 and a frame count of 4n+1.")
        rgb, _, _ = rgba_vae
        opacity = (1 - mask[:1]).unsqueeze(1)
        pixels = image[:1, :, :, :3].movedim(-1, 1)
        if opacity.shape[-2:] != pixels.shape[-2:]:
            opacity = F.interpolate(opacity, size=pixels.shape[-2:], mode="bilinear", align_corners=False)
        first_frame = torch.cat((pixels * opacity + 1 - opacity, opacity.expand_as(pixels)), dim=1)
        first_frame = F.interpolate(2 * first_frame - 1, (height, width), mode="bicubic", align_corners=False)
        device = mm.get_torch_device()
        mm.free_memory(4 * 1024**3, device)
        video = first_frame.to(device).unsqueeze(2)
        video = F.pad(video, (0, 0, 0, 0, 0, frames - 1))
        try:
            rgb.to(device=device, dtype=torch.float32)
            foreground, alpha = video.chunk(2, dim=1)
            encoded = rgb.encode(foreground, alpha, (0, 1)).float().cpu()
        finally:
            rgb.clear_cache()
            rgb.cpu()
        latent = torch.zeros_like(encoded)
        concat_mask = torch.ones_like(encoded[:, :1])
        concat_mask[:, :, 0] = 0
        values = {"concat_latent_image": encoded, "concat_mask": concat_mask}
        return io.NodeOutput(
            node_helpers.conditioning_set_values(positive, values),
            node_helpers.conditioning_set_values(negative, values),
            {"samples": latent},
        )


class WanAlphaPlusPlusDecode(io.ComfyNode):
    """Decode a latent into RGBA frames."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WanAlphaPlusPlusDecode",
            display_name="Wan-Alpha++ RGBA Decode",
            description="Decode a latent into RGBA frames.",
            category=define.category,
            inputs=[
                SchemaDefineHelper.rgba_vae_input(),
                io.Latent.Input("samples"),
                io.Boolean.Input("offload_before_decode", default=False, optional=True),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls, rgba_vae: RgbaVae, samples: io.Latent.Type, offload_before_decode: bool = False
    ) -> io.NodeOutput:
        rgb, alpha, ffn = rgba_vae
        device = mm.get_torch_device()
        if offload_before_decode:
            mm.unload_all_models()
            mm.soft_empty_cache()
        mm.free_memory(4 * 1024**3, device)
        latent = samples["samples"].to(device=device, dtype=torch.float32)
        try:
            rgba = []
            for model in (rgb, alpha):
                model.conv2.to(device=device, dtype=torch.float32)
                model.decoder.to(device=device, dtype=torch.float32)
                decoded = model.decode(latent, (0, 1)).float().clamp_(-1, 1)
                if model is alpha:
                    if ffn is not None:
                        decoded = torch.where(ffn.to(device)(decoded) > 0, decoded, -1)
                    decoded = decoded.mean(dim=1, keepdim=True)
                rgba.append(((decoded + 1) / 2).cpu())
        finally:
            for model in (rgb, alpha):
                model.clear_cache()
                model.cpu()
            if ffn is not None:
                ffn.cpu()
        frames = torch.cat(rgba, dim=1).permute(0, 2, 3, 4, 1)
        return io.NodeOutput(frames.flatten(0, 1))


_FORMAT_PRORES = "ProRes MOV"
_FORMAT_VP8 = "VP8 WebM"
_PRORES_PREVIEW_NOTE = (
    "Browser preview does not play ProRes video. Open the MOV in a player that supports ProRes 4444."
)


def _saved_ui(filename: str, subfolder: str, preview: bool, note: str = "") -> dict:
    lines = [f"Saved {Path(subfolder) / filename}"]
    if note:
        lines.append(note)
    text = {"text": tuple(lines)}
    if not preview:
        return text
    video = ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)]).as_dict()
    return video | text


def _encode_options(fmt: str, rate_control: str, bitrate: int) -> tuple[str, list[str], bool]:
    if rate_control not in ("CBR", "VBR"):
        raise ValueError(f"Unknown rate control: {rate_control}")
    if fmt == _FORMAT_VP8:
        rate = f"{bitrate}k"
        options = [
            "-c:v", "libvpx", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0",
            "-deadline", "good", "-cpu-used", "1", "-b:v", rate,
        ]
        if rate_control == "CBR":
            options += ["-minrate", rate, "-maxrate", rate]
        else:
            options += ["-crf", "8"]
        return ".webm", options, True
    if fmt == _FORMAT_PRORES:
        return ".mov", ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"], False
    raise ValueError(f"Unknown format: {fmt}")


def _save_video(
    frames: Iterable[torch.Tensor],
    shape: torch.Size,
    fps: float,
    filename_prefix: str,
    suffix: str,
    options: list[str],
    preview: bool = False,
    note: str = "",
) -> io.NodeOutput:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe
        ffmpeg = get_ffmpeg_exe()
    _, height, width, channels = shape
    if channels != 4:
        raise ValueError("The video saver requires RGBA images.")
    folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), width, height
    )
    filename = f"{name}_{counter:05}{suffix}"
    output = Path(folder) / filename
    partial = output.with_suffix(f".part{suffix}")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-an", *options, str(partial),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            with process.stdin:
                for frame in frames:
                    mm.throw_exception_if_processing_interrupted()
                    data = (frame.clamp(0, 1) * 255).round().byte().contiguous().cpu()
                    process.stdin.write(data.numpy().tobytes())
            if process.wait():
                raise RuntimeError(f"FFmpeg could not encode {filename}.")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    return io.NodeOutput(ui=_saved_ui(filename, subfolder, preview, note))


def _eased_loop(images: torch.Tensor, count: int) -> Iterator[torch.Tensor]:
    opacity = images[..., 3:4]
    source = torch.cat((images[..., :3] * opacity, opacity), dim=-1)
    for index in range(count):
        phase = (1 - math.cos(2 * math.pi * index / count)) / 2
        position = phase * (len(source) - 1)
        left = int(position)
        frame = torch.lerp(source[left], source[min(left + 1, len(source) - 1)], position - left)
        alpha = frame[..., 3:4]
        frame[..., :3] /= torch.where(alpha > 0, alpha, 1.0)
        yield frame


class SaveWanAlphaPlusPlus(io.ComfyNode):
    """Save RGBA frames as ProRes MOV or VP8 WebM."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SaveWanAlphaPlusPlus",
            display_name="Save Wan-Alpha++",
            description=(
                "Save RGBA frames as ProRes MOV or VP8 WebM, with an optional ease-in and ease-out loop. "
                + _PRORES_PREVIEW_NOTE
            ),
            category=define.category,
            search_aliases=["Save Wan-Alpha++ RGBA MOV", "Save Wan-Alpha++ VP8 Loop"],
            is_output_node=True,
            inputs=[
                io.Image.Input("images"),
                io.Combo.Input(
                    "format",
                    options=[_FORMAT_PRORES, _FORMAT_VP8],
                    default=_FORMAT_PRORES,
                    tooltip=_PRORES_PREVIEW_NOTE,
                ),
                io.Boolean.Input(
                    "ease",
                    display_name="Ease in and out",
                    default=False,
                    tooltip="Build a cosine ease-in and ease-out loop of the given length.",
                ),
                io.Float.Input(
                    "seconds",
                    default=3.0,
                    min=0.1,
                    max=30.0,
                    step=0.1,
                    tooltip="Loop length in seconds. Used when Ease in and out is on.",
                ),
                io.Combo.Input(
                    "rate_control",
                    display_name="CBR or VBR",
                    options=["CBR", "VBR"],
                    default="CBR",
                    tooltip="VP8 rate control. ProRes 4444 ignores this and stays a constant-quality master.",
                ),
                io.Int.Input(
                    "bitrate",
                    display_name="Bitrate per second",
                    default=3000,
                    min=1,
                    max=200000,
                    step=1,
                    display_mode=io.NumberDisplay.number,
                    tooltip="VP8 target in kilobits per second. ProRes 4444 ignores this.",
                ),
                io.Float.Input("fps", default=16.0, min=1, max=120),
                io.String.Input("filename_prefix", default="Wan-Alpha-PlusPlus/rgba"),
            ],
        )

    @classmethod
    def execute(
        cls,
        images: torch.Tensor,
        format: str,
        ease: bool,
        seconds: float,
        rate_control: str,
        bitrate: int,
        fps: float,
        filename_prefix: str,
    ) -> io.NodeOutput:
        if images.shape[-1] != 4:
            raise ValueError("The video saver requires RGBA images.")
        frames: Iterable[torch.Tensor] = images
        if ease:
            frames = _eased_loop(images, max(1, round(fps * seconds)))
        suffix, options, preview = _encode_options(format, rate_control, bitrate)
        note = "" if preview else _PRORES_PREVIEW_NOTE
        return _save_video(frames, images.shape, fps, filename_prefix, suffix, options, preview, note)
