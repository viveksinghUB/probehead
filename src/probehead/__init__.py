"""probehead: turn any LLM or VLM you choose into a fast, calibrated multi-head
classifier, for text, images, documents and video. Ships no weights."""

from . import adapters as _adapters  # noqa: F401  (registers built-in model adapters)
from .adapt import LoRA, TrainConfig, adapt, load_adapter
from .backbone import AdapterRef, Backbone, ModelAdapter, auto_layers, register_adapter
from .bank import Bundle, HeadBank, Report
from .calibrate import Platt, choose_threshold
from .data import Dataset, LeakageError
from .features import Features, FeatureView
from .heads import Head, LogisticHead, SklearnHead
from .ids import BackboneID, BackboneMismatch
from .prompt import Prompt
from .select import compare, select_layer

__version__ = "0.1.0"

__all__ = [
    "AdapterRef", "Backbone", "BackboneID", "BackboneMismatch", "Bundle", "Dataset",
    "Features", "FeatureView", "Head", "HeadBank", "LeakageError", "LoRA", "LogisticHead",
    "ModelAdapter", "Platt", "Prompt", "Report", "SklearnHead", "TrainConfig", "adapt",
    "auto_layers", "choose_threshold", "compare", "load_adapter", "register_adapter",
    "select_layer",
]
