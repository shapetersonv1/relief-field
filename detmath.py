"""Deterministic transcendental kernels.

libm's ``sin`` is not correctly rounded across platforms or libm versions, so
a one-ULP difference in a resample tap or a DCT coefficient flips a rounding
decision and diverges the whole emitted module — which breaks replay
byte-equality.  Every operation below is mandated IEEE-754 exact (add,
subtract, multiply, divide on doubles, plus integer masks), so the result is
bit-identical on every host.
"""

from __future__ import annotations

_PI = 3.141592653589793
_PI_HI = 3.141592653589793115997963468544185161590576171875
_PI_LO = 1.2246467991473532072267649693499342919727845783839e-16
_HALF_PI = 1.5707963267948966


def _sin(t: float) -> float:
    """Deterministic sine.

    Range reduction keeps |r| <= pi/2 with the sign carried by ``k``; a Horner
    form of the odd Taylor series to r^23 then leaves a remainder below double
    resolution for every argument this module produces.
    """
    k = int(t / _PI + (0.5 if t >= 0.0 else -0.5))
    r = (t - k * _PI_HI) - k * _PI_LO
    r2 = r * r
    s = (-1.0 / 25852016738884976640000.0) * r2 + (1.0 / 51090942171709440000.0)
    s = s * r2 - (1.0 / 121645100408832000.0)
    s = s * r2 + (1.0 / 355687428096000.0)
    s = s * r2 - (1.0 / 1307674368000.0)
    s = s * r2 + (1.0 / 6227020800.0)
    s = s * r2 - (1.0 / 39916800.0)
    s = s * r2 + (1.0 / 362880.0)
    s = s * r2 - (1.0 / 5040.0)
    s = s * r2 + (1.0 / 120.0)
    s = s * r2 - (1.0 / 6.0)
    s = s * r2 + 1.0
    out = s * r
    return -out if (k & 1) else out


def _cos(t: float) -> float:
    """Deterministic cosine via the phase-shifted sine kernel."""
    return _sin(t + _HALF_PI)