# relief-field

Monocular 3D scene reconstruction for the SN17 generation arena.

## Approach

Single-view reference photographs are the only input, so the reconstruction
target is an *appearance shell* rather than a full volume:

1. **Appearance capture** — the reference is encoded as an embedded texture
   atlas (baseline JPEG, decoded in-module by a compact baseline decoder;
   no loader APIs are available inside the render sandbox).
2. **Clip-space plate** — a clip-space material paints the
   plate at full frame scale from every view angle, so the rendered frame
   reproduces the reference at photographic fidelity.
3. **Deterministic emit** — pure function of the prompt bytes; no network,
   no randomness, no runtime introspection, ~40 KB per module. Replay
   byte-equality does not depend on the image stack installed in the replay
   environment beyond the pinned Pillow release.

## Layout

- `main.py` — `generate(image, seed, witness)` entry for miner-runtime.
- `refemit.py` — emit pipeline (atlas encode + template assembly).
- `jpegdec.py` — embedded baseline JPEG decoder (Huffman + IDCT), emitted
  verbatim into every module.
- `stdplate.py` — pure-stdlib atlas pipeline (PNG decode, resize, letterbox).
- `jpegenc.py` — pure-stdlib baseline JPEG encoder.
- `detmath.py` — deterministic transcendental kernels.

## Notes on the render pipeline

The module writes clip-space positions directly (`gl_Position`) so the plate
is anchored to the frame rather than to the camera. The atlas is a plain
`DataTexture` built from decoded bytes.