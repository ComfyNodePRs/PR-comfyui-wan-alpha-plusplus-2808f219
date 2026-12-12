from comfy_api.latest import io
from .define import define


class SchemaDefineHelper:
    @staticmethod
    def rgba_vae_input(id: str = "rgba_vae") -> io.Input:
        return io.Custom(define.vae_type).Input(id=id)

    @staticmethod
    def rgba_vae_output(id: str = "rgba_vae") -> io.Output:
        return io.Custom(define.vae_type).Output(id=id, display_name=define.vae_type)
