"""Detector registry."""

from __future__ import annotations

from typing import Any

from iad.models.autoencoder import ConvAutoencoderDetector, LstmAutoencoderDetector
from iad.models.base import Detector
from iad.models.classical import IsolationForestDetector, ZScoreDetector

DETECTORS: dict[str, type[Detector]] = {
    cls.kind: cls
    for cls in (
        ZScoreDetector,
        IsolationForestDetector,
        ConvAutoencoderDetector,
        LstmAutoencoderDetector,
    )
}


def build_detector(kind: str, window: int, seed: int, params: dict[str, Any]) -> Detector:
    try:
        cls = DETECTORS[kind]
    except KeyError:
        raise ValueError(
            f"unknown detector '{kind}' (choose from {', '.join(sorted(DETECTORS))})"
        ) from None
    return cls(window, seed, **params)


__all__ = ["DETECTORS", "Detector", "build_detector"]
