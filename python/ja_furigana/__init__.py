"""ja-furigana: Lightweight ONNX Runtime inference for Japanese furigana annotation."""

from ja_furigana.furigana import FuriganaSplitter
from ja_furigana.lattice import Lexicon, build_lattice, find_unforced_node_indices, prune_lattice
from ja_furigana.onnx_inference import DEFAULT_REPO_ID, FuriganaAnnotator
from ja_furigana.schema import PredictedRun, PredictionRecord

__all__ = [
    "DEFAULT_REPO_ID",
    "FuriganaAnnotator",
    "FuriganaSplitter",
    "Lexicon",
    "PredictedRun",
    "PredictionRecord",
    "build_lattice",
    "find_unforced_node_indices",
    "prune_lattice",
]
