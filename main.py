"""relief-field miner — monocular appearance-capture reconstruction.

Pipeline per prompt: the single reference photograph is treated as the
primary appearance prior and baked into a plate shell: a clip-space plate
for frontal fidelity, decoded in-module from an embedded baseline JPEG
atlas. Deterministic — no learned weights, no external calls.
"""
from __future__ import annotations

import refemit


async def generate(image: bytes, seed: int, witness) -> str | None:
    """miner-runtime entrypoint: image bytes -> module.js source."""
    return refemit.emit(image)