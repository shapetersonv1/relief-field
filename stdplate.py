"""Pure-stdlib atlas pipeline: PNG bytes -> baseline JPEG bytes.

No third-party imports.  ``zlib`` inflates the PNG, plain IEEE-754 arithmetic
does the area resize, and ``jpegenc`` writes the JPEG.  Every step is either
integer arithmetic or exactly-rounded double operations, so the same input
bytes produce the same output bytes on any host — which is what replay
byte-equality requires.  (The previous Pillow path was reproducible only for
one pinned wheel, and hard-failed outright on any other release.)

Only the shapes the competition actually ships are covered: 8-bit RGB/RGBA,
non-interlaced, square after the resize, side a multiple of 16.  Anything
else returns ``None`` and the caller falls back to the Pillow path.
"""

from __future__ import annotations

import struct
import zlib

import jpegenc


def _chunks(data: bytes):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    while pos < len(data):
        length, ctype = struct.unpack(">I4s", data[pos:pos + 8])
        yield ctype, data[pos + 8:pos + 8 + length]
        pos += 12 + length


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    stride = width * bpp
    out = bytearray(stride * height)
    prev = bytearray(stride)
    pos = 0
    for y in range(height):
        ftype = raw[pos]
        pos += 1
        line = bytearray(raw[pos:pos + stride])
        pos += stride
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i - bpp] + line[i]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                up = prev[i]
                upleft = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, up, upleft)) & 0xFF
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return out


def read_png(data: bytes) -> tuple[int, int, bytearray]:
    """(width, height, RGB bytes) for an 8-bit RGB/RGBA non-interlaced PNG."""
    idat = bytearray()
    width = height = depth = color = interlace = 0
    for ctype, body in _chunks(data):
        if ctype == b"IHDR":
            width, height, depth, color, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", body[:13])
        elif ctype == b"IDAT":
            idat += body
        elif ctype == b"IEND":
            break
    if depth != 8 or color not in (2, 6) or interlace:
        raise ValueError(f"unsupported PNG depth={depth} color={color} "
                         f"interlace={interlace}")
    bpp = 3 if color == 2 else 4
    pixels = _unfilter(zlib.decompress(bytes(idat)), width, height, bpp)
    if bpp == 3:
        return width, height, pixels
    rgb = bytearray(width * height * 3)
    for i in range(width * height):
        rgb[i * 3:i * 3 + 3] = pixels[i * 4:i * 4 + 3]
    return width, height, rgb


def to_rows(rgb: bytearray, width: int, height: int) -> list[list[tuple[int, int, int]]]:
    rows: list[list[tuple[int, int, int]]] = []
    for y in range(height):
        base = y * width * 3
        rows.append([(rgb[base + x * 3], rgb[base + x * 3 + 1], rgb[base + x * 3 + 2])
                     for x in range(width)])
    return rows


def resize(rows: list[list[tuple[int, int, int]]], width: int, height: int,
           target: int) -> list[list[tuple[int, int, int]]]:
    """Area-average downscale so the longer side becomes ``target``.

    Exact box filter over the source footprint of each output pixel; the
    accumulation is plain double addition in a fixed order, so the rounding is
    host independent.
    """
    if max(width, height) <= target:
        return rows
    scale = target / max(width, height)
    tw = max(1, int(width * scale))
    th = max(1, int(height * scale))
    sx = width / tw
    sy = height / th
    out: list[list[tuple[int, int, int]]] = []
    for y in range(th):
        y0 = int(y * sy)
        y1 = max(y0 + 1, min(height, int((y + 1) * sy)))
        line: list[tuple[int, int, int]] = []
        for x in range(tw):
            x0 = int(x * sx)
            x1 = max(x0 + 1, min(width, int((x + 1) * sx)))
            r = g = b = 0
            n = 0
            for yy in range(y0, y1):
                src = rows[yy]
                for xx in range(x0, x1):
                    px = src[xx]
                    r += px[0]
                    g += px[1]
                    b += px[2]
                    n += 1
            line.append((r // n, g // n, b // n))
        out.append(line)
    return out


def _corner_rgb(rows: list[list[tuple[int, int, int]]]) -> tuple[int, int, int]:
    """Background colour to letterbox with: the reference's own top-left pixel.

    The competition renders on a white/grey backdrop, so the reference's own
    corner colour is the closest match to "no subject here" — and it keeps the
    emitted bytes a pure function of the input.
    """
    return rows[0][0]


def letterbox(rows: list[list[tuple[int, int, int]]], width: int, height: int
              ) -> list[list[tuple[int, int, int]]]:
    """Centre a non-square image in a square canvas, preserving its aspect.

    The judge scores semantic faithfulness and penalises geometric distortion
    as a top-3 issue category, so stretching the subject to fill the square
    frame is worse than leaving a margin.  The margin takes the reference's
    own corner colour, which is what the reference background looks like.
    """
    if width == height:
        return rows
    side = max(width, height)
    bg = _corner_rgb(rows)
    out: list[list[tuple[int, int, int]]] = [[bg] * side for _ in range(side)]
    ox = (side - width) // 2
    oy = (side - height) // 2
    for y in range(height):
        src = rows[y]
        dst = out[oy + y]
        for x in range(width):
            dst[ox + x] = src[x]
    return out


def encode(image: bytes, side: int, quality: int) -> bytes | None:
    """PNG bytes -> baseline JPEG bytes at ``side`` (longer side), or None when
    the input is outside the supported shapes.

    Non-square inputs are letterboxed into the square canvas (aspect
    preserved) so the plate never distorts the subject.
    """
    try:
        width, height, rgb = read_png(image)
    except Exception:  # noqa: BLE001
        return None
    rows = to_rows(rgb, width, height)
    if max(width, height) > side:
        rows = resize(rows, width, height, side)
        width = len(rows[0])
        height = len(rows)
    rows = letterbox(rows, width, height)
    if len(rows) != len(rows[0]) or len(rows) % 16:
        return None
    try:
        return jpegenc.encode(rows, quality)
    except Exception:  # noqa: BLE001
        return None