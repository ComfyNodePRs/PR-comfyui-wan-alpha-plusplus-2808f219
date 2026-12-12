from comfy_api.latest import ComfyAPI, ComfyExtension, io

WEB_DIRECTORY = "./web"
__all__ = ["WEB_DIRECTORY"]
from .wan_alpha_plusplus import (
    LoadWanAlphaPlusPlusVAE,
    SaveWanAlphaPlusPlus,
    WanAlphaPlusPlusConditioning,
    WanAlphaPlusPlusDecode,
)

_SAVE_NODE_ID = "SaveWanAlphaPlusPlus"


async def _register_save_replacements() -> None:
    api = ComfyAPI()
    await api.node_replacement.register(io.NodeReplace(
        new_node_id=_SAVE_NODE_ID,
        old_node_id="SaveWanAlphaPlusPlusVideo",
        old_widget_ids=["fps", "filename_prefix"],
        input_mapping=[
            {"new_id": "images", "old_id": "images"},
            {"new_id": "fps", "old_id": "fps"},
            {"new_id": "filename_prefix", "old_id": "filename_prefix"},
            {"new_id": "format", "set_value": "ProRes MOV"},
            {"new_id": "ease", "set_value": False},
        ],
    ))
    await api.node_replacement.register(io.NodeReplace(
        new_node_id=_SAVE_NODE_ID,
        old_node_id="SaveWanAlphaPlusPlusVP8Loop",
        old_widget_ids=["fps", "seconds", "filename_prefix"],
        input_mapping=[
            {"new_id": "images", "old_id": "images"},
            {"new_id": "fps", "old_id": "fps"},
            {"new_id": "seconds", "old_id": "seconds"},
            {"new_id": "filename_prefix", "old_id": "filename_prefix"},
            {"new_id": "format", "set_value": "VP8 WebM"},
            {"new_id": "ease", "set_value": True},
            {"new_id": "rate_control", "set_value": "VBR"},
        ],
    ))


class WanAlphaPlusPlusExtension(ComfyExtension):
    async def on_load(self) -> None:
        await _register_save_replacements()

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            LoadWanAlphaPlusPlusVAE,
            WanAlphaPlusPlusConditioning,
            WanAlphaPlusPlusDecode,
            SaveWanAlphaPlusPlus,
        ]


async def comfy_entrypoint() -> WanAlphaPlusPlusExtension:
    return WanAlphaPlusPlusExtension()
