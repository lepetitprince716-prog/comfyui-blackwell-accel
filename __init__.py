"""Optional ComfyUI nodes for NVIDIA Blackwell acceleration. Importing neither builds code nor patches models."""

__version__ = "0.3.0"


class BlackwellPhaseOne:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",)},
            "optional": {
                "bypass": ("BOOLEAN", {"default": False}),
                "h3_norm": ("BOOLEAN", {"default": False}),
                "moss_situ": ("BOOLEAN", {"default": False}),
                "epilogue_mode": (["auto", "exact_epilogue", "fused_b"], {"default": "auto"}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    CATEGORY = "experimental/blackwell"
    FUNCTION = "apply"

    def apply(self, model, bypass=False, h3_norm=False, moss_situ=False, epilogue_mode="auto"):
        from .ops import accelerate

        return (
            accelerate(
                model, bypass=bypass, h3_norm=h3_norm, moss_situ=moss_situ, epilogue_mode=epilogue_mode
            ),
        )


class BlackwellH3MixedVAE:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"vae": ("VAE",)},
            "optional": {
                "enabled": ("BOOLEAN", {"default": False}),
                "batch_tiles": ("INT", {"default": 4, "min": 1, "max": 16}),
            },
        }

    RETURN_TYPES = ("VAE",)
    CATEGORY = "experimental/blackwell"
    FUNCTION = "apply"

    def apply(self, vae, enabled=False, batch_tiles=4):
        from .h3_vae import wrap_comfy_vae

        return (wrap_comfy_vae(vae, enabled=enabled, batch_tiles=batch_tiles),)


NODE_CLASS_MAPPINGS = {
    "BlackwellPhaseOne": BlackwellPhaseOne,
    "BlackwellH3MixedVAE": BlackwellH3MixedVAE,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BlackwellPhaseOne": "Blackwell Accelerate (v0.3.0)",
    "BlackwellH3MixedVAE": "Blackwell H3 Mixed-Precision VAE (v0.3.0)",
}
