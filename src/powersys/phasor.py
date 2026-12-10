"""Phasor and complex-number helpers.

Angles in the public API are in degrees because textbooks and one-line
diagrams quote them that way. numpy works in radians internally.
"""

import numpy as np
from numpy.typing import ArrayLike

# Symmetrical-component operator a = 1 at 120 degrees.
A_OP = np.exp(2j * np.pi / 3)


def polar(mag: ArrayLike, angle_deg: ArrayLike) -> np.ndarray:
    """Build complex values from magnitude and angle.

    Args:
        mag: Magnitude(s).
        angle_deg: Angle(s) in degrees.

    Returns:
        Complex value(s) mag * exp(j * angle).
    """
    return np.asarray(mag) * np.exp(1j * np.deg2rad(angle_deg))


def to_polar(z: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Split complex values into magnitude and angle.

    Args:
        z: Complex value(s).

    Returns:
        (magnitude, angle in degrees).
    """
    z = np.asarray(z)
    return np.abs(z), np.rad2deg(np.angle(z))


def fmt(z: complex, digits: int = 4, unit: str = "") -> str:
    """Format a complex number in polar form, for example '1.0200 ∠ -5.32°'.

    Args:
        z: Value to format.
        digits: Decimal places for the magnitude.
        unit: Optional unit appended after the angle.

    Returns:
        The formatted string.
    """
    mag, ang = to_polar(complex(z))
    suffix = f" {unit}" if unit else ""
    return f"{mag:.{digits}f} ∠ {ang:.2f}°{suffix}"


def fmt_rect(z: complex, digits: int = 4, unit: str = "") -> str:
    """Format a complex number in rectangular form, for example '0.9800 - j0.1200'.

    Args:
        z: Value to format.
        digits: Decimal places for both parts.
        unit: Optional unit appended at the end.

    Returns:
        The formatted string.
    """
    z = complex(z)
    sign = "+" if z.imag >= 0 else "-"
    suffix = f" {unit}" if unit else ""
    return f"{z.real:.{digits}f} {sign} j{abs(z.imag):.{digits}f}{suffix}"


def sym_matrix() -> np.ndarray:
    """Symmetrical-component transformation matrix A, with V_abc = A @ V_012.

    Returns:
        The 3 x 3 complex matrix [[1, 1, 1], [1, a^2, a], [1, a, a^2]].
    """
    a = A_OP
    return np.array([[1, 1, 1], [1, a**2, a], [1, a, a**2]])


def abc_to_012(v_abc: ArrayLike) -> np.ndarray:
    """Convert phase quantities to sequence quantities.

    Args:
        v_abc: Phase a, b, c phasors.

    Returns:
        Zero, positive and negative sequence phasors.
    """
    return np.linalg.solve(sym_matrix(), np.asarray(v_abc, dtype=complex))


def seq_to_abc(v_012: ArrayLike) -> np.ndarray:
    """Convert sequence quantities to phase quantities.

    Args:
        v_012: Zero, positive and negative sequence phasors.

    Returns:
        Phase a, b, c phasors.
    """
    return sym_matrix() @ np.asarray(v_012, dtype=complex)
