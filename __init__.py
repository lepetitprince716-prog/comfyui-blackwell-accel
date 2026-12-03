"""Optional ComfyUI node. Importing it neither builds code nor patches a model."""

__version__ = "0.2.1"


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


NODE_CLASS_MAPPINGS = {"BlackwellPhaseOne": BlackwellPhaseOne}
NODE_DISPLAY_NAME_MAPPINGS = {"BlackwellPhaseOne": "Blackwell Accelerate (v0.2.1)"}
