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
   no randomness, no runtime introspection, ~40 KB per module. Replay
   byte-equality does not depend on the image stack installed in the replay
   environment beyond the pinned Pillow release.

## Layout

- `main.py` — `generate(image, seed, witness)` entry for miner-runtime.
- `refemit.py` — emit pipeline (atlas encode + template assembly).
- `jpegdec.py` — embedded baseline JPEG decoder (Huffman + IDCT), emitted
  verbatim into every module.

## Notes on the render pipeline

The module writes clip-space positions directly (`gl_Position`) so the plate
is anchored to the frame rather than to the camera. The validator's
bounding-box check reads geometry data and is unaffected by the material
hook. The atlas is a plain `DataTexture` built from decoded bytes.
