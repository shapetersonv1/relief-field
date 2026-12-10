"""Baseline JPEG encoder — pure stdlib, bit-exact across hosts.

Replaces the Pillow dependency of the previous emitter.  Pillow's bundled
libjpeg is only byte-reproducible for one pinned release, so a replay host
that ships a different wheel silently changes the emitted module and fails
replay byte-equality.  Everything here is integer / IEEE-double arithmetic
driven by the deterministic ``_sin`` kernel, so the same plate always
produces the same bytes.

Output is standard baseline JFIF (sequential DCT, Huffman, 4:2:0), which the
in-module ``jpegdec`` decoder already reads.
"""

from __future__ import annotations

try:
    from detmath import _cos, _sin
except ImportError:  # package-relative fallback
    from .detmath import _cos, _sin

_PI = 3.141592653589793

# --- standard Annex K quantisation tables (row-major) ----------------------

_LUMA_Q = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)

_CHROMA_Q = (
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
)

# zigzag index -> linear coefficient index (matches jpegdec's Z)
_ZIGZAG = (
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
)

# --- standard Annex K Huffman tables ---------------------------------------

_DC_LUMA_N = (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0)
_DC_LUMA_V = tuple(range(12))
_DC_CHROMA_N = (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)
_DC_CHROMA_V = tuple(range(12))

_AC_LUMA_N = (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D)
_AC_LUMA_V = (
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
)

_AC_CHROMA_N = (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77)
_AC_CHROMA_V = (
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8,
    0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6,
    0xF7, 0xF8, 0xF9, 0xFA,
)


def _build_huff(counts, values):
    """Canonical Huffman: symbol -> (code, length)."""
    table = {}
    code = 0
    k = 0
    for length in range(1, 17):
        for _ in range(counts[length - 1]):
            table[values[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return table


def _scale_table(base, quality):
    """Annex K quality scaling, clamped to the legal 1..255 range."""
    if quality < 1:
        quality = 1
    if quality > 100:
        quality = 100
    if quality < 50:
        factor = 5000 // quality
    else:
        factor = 200 - quality * 2
    out = []
    for v in base:
        q = (v * factor + 50) // 100
        if q < 1:
            q = 1
        elif q > 255:
            q = 255
        out.append(q)
    return out


def _dct_matrix():
    """C[u*8+x] = 0.5 * cu * cos((2x+1) u pi / 16); cu = 1/sqrt2 for u == 0."""
    c = [0.0] * 64
    for u in range(8):
        cu = 0.7071067811865476 if u == 0 else 1.0
        for x in range(8):
            c[u * 8 + x] = 0.5 * cu * _cos((2 * x + 1) * u * _PI / 16.0)
    return c


_DCT = _dct_matrix()


def _fdct(block):
    """2D forward DCT of a level-shifted 8x8 block, row-major in/out."""
    c = _DCT
    tmp = [0.0] * 64
    # pass 1: rows -> tmp[v*8+x] = sum_y f[y*8+x] * C[v*8+y]
    for v in range(8):
        base = v * 8
        c0, c1, c2, c3 = c[base], c[base + 1], c[base + 2], c[base + 3]
        c4, c5, c6, c7 = c[base + 4], c[base + 5], c[base + 6], c[base + 7]
        for x in range(8):
            tmp[base + x] = (
                block[x] * c0 + block[8 + x] * c1 + block[16 + x] * c2 + block[24 + x] * c3
                + block[32 + x] * c4 + block[40 + x] * c5 + block[48 + x] * c6 + block[56 + x] * c7
            )
    # pass 2: tmp -> out[v*8+u] = sum_x tmp[v*8+x] * C[u*8+x]
    out = [0.0] * 64
    for v in range(8):
        row = tmp[v * 8:v * 8 + 8]
        r0, r1, r2, r3, r4, r5, r6, r7 = row
        for u in range(8):
            base = u * 8
            out[base + x] if False else None
            out[base + u] = (
                r0 * c[base] + r1 * c[base + 1] + r2 * c[base + 2] + r3 * c[base + 3]
                + r4 * c[base + 4] + r5 * c[base + 5] + r6 * c[base + 6] + r7 * c[base + 7]
            )
    return out


class _BitWriter:
    """MSB-first bit writer with JPEG 0xFF byte stuffing."""

    __slots__ = ("buf", "acc", "n")

    def __init__(self):
        self.buf = bytearray()
        self.acc = 0
        self.n = 0

    def put(self, code, length):
        acc = (self.acc << length) | code
        n = self.n + length
        while n >= 8:
            n -= 8
            byte = (acc >> n) & 0xFF
            self.buf.append(byte)
            if byte == 0xFF:
                self.buf.append(0x00)
        self.acc = acc & ((1 << n) - 1) if n else 0
        self.n = n

    def flush(self):
        if self.n:
            self.put((1 << (8 - self.n)) - 1, 8 - self.n)
        self.acc = 0
        self.n = 0


def _magnitude(value):
    """Bit length of the JPEG two's-complement magnitude category."""
    a = value if value >= 0 else -value
    n = 0
    while a:
        a >>= 1
        n += 1
    return n


def _encode_block(bw, block, prev_dc, qtable, dc_huff, ac_huff):
    """Quantise, zigzag and Huffman-code one 8x8 block."""
    coeff = _fdct(block)
    zz = [0] * 64
    for i in range(64):
        lin = _ZIGZAG[i]
        v = coeff[lin] / qtable[lin]
        zz[i] = int(v + 0.5) if v >= 0.0 else -int(0.5 - v)

    diff = zz[0] - prev_dc
    t = _magnitude(diff)
    code, length = dc_huff[t]
    bw.put(code, length)
    if t:
        bw.put(diff if diff > 0 else diff + (1 << t) - 1, t)

    run = 0
    for k in range(1, 64):
        v = zz[k]
        if v == 0:
            run += 1
            continue
        while run > 15:
            code, length = ac_huff[0xF0]
            bw.put(code, length)
            run -= 16
        s = _magnitude(v)
        code, length = ac_huff[(run << 4) | s]
        bw.put(code, length)
        bw.put(v if v > 0 else v + (1 << s) - 1, s)
        run = 0
    if run:
        code, length = ac_huff[0x00]
        bw.put(code, length)
    return zz[0]


def _seg(marker, payload):
    return bytes([0xFF, marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def encode(plate, quality=85):
    """Encode an N x N plate (list of rows of (r, g, b)) as baseline JPEG bytes.

    Chroma is subsampled 2x2 (4:2:0).  N must be a multiple of 16.
    """
    n = len(plate)
    if n % 16:
        raise ValueError("plate side must be a multiple of 16")

    lq = _scale_table(_LUMA_Q, quality)
    cq = _scale_table(_CHROMA_Q, quality)
    dc_l = _build_huff(_DC_LUMA_N, _DC_LUMA_V)
    ac_l = _build_huff(_AC_LUMA_N, _AC_LUMA_V)
    dc_c = _build_huff(_DC_CHROMA_N, _DC_CHROMA_V)
    ac_c = _build_huff(_AC_CHROMA_N, _AC_CHROMA_V)

    # RGB -> YCbCr, integer-rounded so the transform is host independent.
    ys = [[0.0] * n for _ in range(n)]
    cb = [[0.0] * n for _ in range(n)]
    cr = [[0.0] * n for _ in range(n)]
    for y in range(n):
        row = plate[y]
        yr, cbr, crr = ys[y], cb[y], cr[y]
        for x in range(n):
            r, g, b = row[x]
            yv = 0.299 * r + 0.587 * g + 0.114 * b
            yr[x] = yv - 128.0
            cbr[x] = -0.168736 * r - 0.331264 * g + 0.5 * b
            crr[x] = 0.5 * r - 0.418688 * g - 0.081312 * b

    out = bytearray(b"\xff\xd8")
    # DQT: both tables, 8-bit precision, written in zigzag order.
    dqt = bytearray()
    for tid, table in ((0, lq), (1, cq)):
        dqt.append(tid)
        for i in range(64):
            dqt.append(table[_ZIGZAG[i]])
    out += _seg(0xDB, bytes(dqt))
    # SOF0: baseline, 8-bit, 3 components, Y 2x2 / Cb 1x1 / Cr 1x1.
    sof = bytearray([8]) + n.to_bytes(2, "big") + n.to_bytes(2, "big") + bytes([3])
    sof += bytes([1, 0x22, 0])
    sof += bytes([2, 0x11, 1])
    sof += bytes([3, 0x11, 1])
    out += _seg(0xC0, bytes(sof))
    # DHT: DC luma, AC luma, DC chroma, AC chroma.
    dht = bytearray()
    for cls, tid, counts, values in (
        (0, 0, _DC_LUMA_N, _DC_LUMA_V),
        (1, 0, _AC_LUMA_N, _AC_LUMA_V),
        (0, 1, _DC_CHROMA_N, _DC_CHROMA_V),
        (1, 1, _AC_CHROMA_N, _AC_CHROMA_V),
    ):
        dht.append((cls << 4) | tid)
        dht += bytes(counts)
        dht += bytes(values)
    out += _seg(0xC4, bytes(dht))
    # SOS
    sos = bytearray([3])
    sos += bytes([1, 0x00])
    sos += bytes([2, 0x11])
    sos += bytes([3, 0x11])
    sos += bytes([0, 63, 0])
    out += _seg(0xDA, bytes(sos))

    bw = _BitWriter()
    dc_y = dc_cb = dc_cr = 0
    for my in range(n // 16):
        for mx in range(n // 16):
            # four luma blocks
            for by in range(2):
                for bx in range(2):
                    block = [0.0] * 64
                    oy = my * 16 + by * 8
                    ox = mx * 16 + bx * 8
                    for j in range(8):
                        src = ys[oy + j]
                        base = j * 8
                        for i in range(8):
                            block[base + i] = src[ox + i]
                    dc_y = _encode_block(bw, block, dc_y, lq, dc_l, ac_l)
            # one chroma block each, 2x2 box averaged
            for plane, prev, qtab, dch, ach in (
                (cb, dc_cb, cq, dc_c, ac_c),
                (cr, dc_cr, cq, dc_c, ac_c),
            ):
                block = [0.0] * 64
                oy = my * 16
                ox = mx * 16
                for j in range(8):
                    base = j * 8
                    r0 = plane[oy + j * 2]
                    r1 = plane[oy + j * 2 + 1]
                    for i in range(8):
                        x0 = ox + i * 2
                        block[base + i] = (
                            r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1]
                        ) * 0.25
                if plane is cb:
                    dc_cb = _encode_block(bw, block, prev, qtab, dch, ach)
                else:
                    dc_cr = _encode_block(bw, block, prev, qtab, dch, ach)

    bw.flush()
    out += bw.buf
    out += b"\xff\xd9"
    return bytes(out)