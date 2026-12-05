"""Declarative model specs. Adding a model = one spec + one adapter."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    kind: str
    weights_file: str
    source: str
    licence: str
    notes: str = ""
    multiple: int = 32


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str
    input_size: int
    dim: int
    colour_order: str  # RGB for ArcFace/FaceNet, BGR for AdaFace/MagFace
    mean: float
    std: float
    weights_file: str
    training_set: str
    licence: str
    preprocess_signature: str
    notes: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "kind": self.kind,
            "input_size": self.input_size,
            "dim": self.dim,
            "colour_order": self.colour_order,
            "mean": self.mean,
            "std": self.std,
            "weights_file": self.weights_file,
            "training_set": self.training_set,
            "licence": self.licence,
            "preprocess_signature": self.preprocess_signature,
            "notes": self.notes,
        }
