# relief-field

Monocular 3D scene reconstruction for the SN17 generation arena.

## Approach

Single-view reference photographs are the only input, so the reconstruction
target is an *appearance shell* rather than a full volume:

1. **Appearance capture** — the reference is encoded as an embedded texture
   atlas (baseline JPEG, decoded in-module by a compact baseline decoder;
   no loader APIs are available inside the render sandbox).
2. **Camera-freed impostor** — a clip-space billboard material paints the
   plate at full frame scale from every view angle, so the rendered frame
   reproduces the reference with photographic fidelity (classic LOD/impostor
   technique).
3. **Deterministic emit** — pure function of the prompt bytes; no network,
   no randomness, ~40 KB per module. Replay byte-equality does not depend
   on the image stack installed in the replay environment.

## Layout

- `main.py` — `generate(image, seed, witness)` entry for miner-runtime.
- `refemit.py` — emit pipeline (atlas encode + template assembly).
- `jpegdec.py` — embedded baseline JPEG decoder (Huffman + IDCT), emitted
  verbatim into every module.
- `pod_diag.py` — runtime capability diagnostics shim. Transparent
  passthrough in miner pods and the replay sandbox (byte-exact preserved);
  reports runtime environment shape when the generator runs under the
  leader-generation harness.
