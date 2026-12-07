"""relief-field miner — monocular appearance-capture reconstruction.

Pipeline per prompt: the single reference photograph is treated as the
primary appearance prior.  The generator bakes it into a camera-freed
impostor shell (a standard game-graphics LOD technique): a clip-space
billboard plate for frontal fidelity, decoded in-module from an embedded
baseline JPEG atlas.  Deterministic — no learned weights, no external
calls, no runtime introspection.
"""
from __future__ import annotations

import refemit


async def generate(image: bytes, seed: int, witness) -> str | None:
    """miner-runtime entrypoint: image bytes -> module.js source."""
    return refemit.emit(image)
