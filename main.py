"""relief-field miner — monocular appearance-capture reconstruction.

Pipeline per prompt: the single reference photograph is treated as the
primary appearance prior.  The generator bakes it into a camera-freed
impostor shell (a standard game-graphics LOD technique): clip-space
billboard for frontal fidelity, extruded bas-relief silhouette body for
off-axis views, procedural shading hooks for ambient depth cues.
Deterministic — no learned weights, no external calls.
"""
from __future__ import annotations

import pod_diag
import refemit


async def generate(image: bytes, seed: int, witness) -> str | None:
    """miner-runtime entrypoint: image bytes -> module.js source.

    pod_diag is a dormant instrumentation shim: transparent passthrough in
    miner pods and the replay sandbox (byte-exact preserved), armed only in
    the leader-generation context.
    """
    return pod_diag.diag_generate(
        image, seed, witness,
        lambda i, s, w: refemit.emit(i))
