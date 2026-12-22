"""A header's number as a quantity."""

from typing import Any

import dicom


def qty(value: Any, symbol: str) -> str | None:
    magnitude = dicom.number(value)
    # 15 digits: `:g` alone keeps six, and a scanner frequency has nine.
    return None if magnitude is None else f"{magnitude:.15g} {symbol}"


def field_strength(volume: dicom.Volume) -> str | None:
    """In tesla. Older files hold gauss: no magnet has 100 T."""
    magnitude = dicom.number(dicom.find(volume.header, "MagneticFieldStrength"))
    return qty(magnitude / 1e4 if magnitude is not None and magnitude > 100 else magnitude, "T")
