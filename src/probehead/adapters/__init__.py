"""Built-in model adapters. Register your own with probehead.register_adapter()."""
from ..backbone import register_adapter

_VISION_HINTS = ("-vl", "_vl", "vl-", "vision", "omni")


def _is_vision(model_id: str, modality):
    if modality is not None:
        return modality == "vision"
    m = model_id.lower()
    return any(h in m for h in _VISION_HINTS)


def _text(**opts):
    from .hf_text import HFTextAdapter
    return HFTextAdapter(**opts)


def _vision(**opts):
    from .hf_vision import HFVisionAdapter
    return HFVisionAdapter(**opts)


def _toy(**opts):
    from .toy import ToyAdapter
    return ToyAdapter(**opts)


# Fallback order: later registrations are tried first.
register_adapter(lambda m, mod: not _is_vision(m, mod), _text)
register_adapter(lambda m, mod: _is_vision(m, mod), _vision)
register_adapter(lambda m, mod: m.startswith("toy/"), _toy)
