"""The scanner behind a study, in typed parts.

One MR scanner per system and field strength, with every coil its series used, so a series that
swaps the coil is not another scanner: which it used is in its recording. A coil the header does
not name is there all the same: something transmitted, and something listened.
"""

import re
from collections.abc import Sequence
from typing import Any

from mikro.api.schema import (
    CtDetectorInput,
    CtFilterInput,
    CtGantryInput,
    CtHardwareInput,
    CtScannerInput,
    CtTableInput,
    CtTubeInput,
    MrCoilInput,
    MrCoilType,
    MrGradientInput,
    MrHardwareInput,
    MrMagnetInput,
    MrScannerInput,
    MrTableInput,
)

import dicom
from quantity import field_strength
from recorded import text


def _said(volume: dicom.Volume, keyword: str) -> str | None:
    value = dicom.find(volume.header, keyword)
    return text(value) if isinstance(value, str) else None


def _coil_id(name: str) -> str:
    return "coil-" + (re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "unnamed")


def transmit_coil(volume: dicom.Volume) -> str:
    """The transmit coil's id in the scanner."""
    name = _said(volume, "TransmitCoilName")
    return _coil_id(name) if name else "transmit"


def receive_coil(volume: dicom.Volume) -> str:
    name = _said(volume, "ReceiveCoilName")
    return _coil_id(name) if name else "receive"


def _system(volume: dicom.Volume) -> tuple[str | None, ...]:
    return (
        _said(volume, "Manufacturer"),
        _said(volume, "ManufacturerModelName"),
        _said(volume, "DeviceSerialNumber"),
        field_strength(volume),
    )


def scanner(volume: dicom.Volume, study: Sequence[dicom.Volume]) -> MrHardwareInput:
    """The scanner of ``volume``, with every coil the series of ``study`` used on it."""
    manufacturer, model, serial, field = _system(volume)
    coils: dict[str, dict[str, Any]] = {}
    for other in study:
        if str(other.header.get("Modality", "")).upper() != "MR" or _system(other) != _system(volume):
            continue
        for id_, does, prefix in (
            (transmit_coil(other), "transmits", "TransmitCoil"),
            (receive_coil(other), "receives", "ReceiveCoil"),
        ):
            coil = coils.setdefault(id_, {"id": id_, "label": _said(other, f"{prefix}Name")})
            coil[does] = True  # seen doing it; never seen is not "cannot"
            kind = MrCoilType.__members__.get(_said(other, f"{prefix}Type") or "")
            if kind is not None:
                coil.setdefault("coil_type", kind)
            maker = _said(other, f"{prefix}ManufacturerName")
            if maker:
                coil.setdefault("manufacturer", maker)
    return MrHardwareInput(
        components=(
            MrScannerInput(id="scanner", manufacturer=manufacturer, model=model, serial_number=serial),
            *([MrMagnetInput(id="magnet", field_strength=field)] if field else []),
            MrGradientInput(id="gradients"),
            *(MrCoilInput(**coils[id_]) for id_ in sorted(coils)),
            MrTableInput(id="table"),
        )
    )


def ct_scanner(volume: dicom.Volume) -> CtHardwareInput:
    manufacturer, model, serial, _ = _system(volume)
    filter_, material = _said(volume, "FilterType"), _said(volume, "FilterMaterial")
    if filter_ and filter_.upper() in ("NONE", "NO FILTER"):
        filter_ = None
    return CtHardwareInput(
        components=(
            CtScannerInput(id="scanner", manufacturer=manufacturer, model=model, serial_number=serial),
            CtTubeInput(id="tube"),
            *([CtFilterInput(id="filter", label=filter_, material=material)] if filter_ or material else []),
            CtGantryInput(id="gantry"),
            CtTableInput(id="table"),
            CtDetectorInput(id="detector"),
        )
    )
