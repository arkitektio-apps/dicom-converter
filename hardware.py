"""The scanner behind a study: its parts, and what goes between them and who lay in it.

One MR scanner per system and field strength, with every coil its series used, so a series that
swaps the coil is not another scanner: which it used is in its recording. A coil the header does
not name is there all the same: something transmitted, and something listened.
"""

import re
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from mikro.api.schema import (
    CoilInput,
    CoilNominalInput,
    CoilType,
    ConsoleInput,
    DetectorInput,
    FieldEdgeInput,
    FilterInput,
    FilterNominalInput,
    GantryInput,
    GradientInput,
    MagnetInput,
    MagnetNominalInput,
    RadioEdgeInput,
    RecordedWithInput,
    SampleInput,
    StageInput,
    XrayEdgeInput,
    XrayTubeInput,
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


def scanner(volume: dicom.Volume, study: Sequence[dicom.Volume]) -> RecordedWithInput:
    """The scanner of ``volume``, with every coil the series of ``study`` used on it."""
    manufacturer, model, serial, field = _system(volume)
    coils: dict[str, dict[str, Any]] = {}
    sold_as: dict[str, dict[str, Any]] = {}
    for other in study:
        if str(other.header.get("Modality", "")).upper() != "MR" or _system(other) != _system(volume):
            continue
        for id_, does, prefix in (
            (transmit_coil(other), "transmits", "TransmitCoil"),
            (receive_coil(other), "receives", "ReceiveCoil"),
        ):
            coil = coils.setdefault(id_, {"id": id_, "label": _said(other, f"{prefix}Name")})
            is_a = sold_as.setdefault(id_, {})
            is_a[does] = True  # seen doing it; never seen is not "cannot"
            kind = CoilType.__members__.get(_said(other, f"{prefix}Type") or "")
            if kind is not None:
                is_a.setdefault("coil_type", kind)
            maker = _said(other, f"{prefix}ManufacturerName")
            if maker:
                coil.setdefault("manufacturer", maker)
    magnet = [MagnetInput(id="magnet", nominal=MagnetNominalInput(field_strength=field))] if field else []
    ids = sorted(coils)
    return RecordedWithInput(
        elements=(
            ConsoleInput(id="scanner", manufacturer=manufacturer, model=model, serial_number=serial),
            *magnet,
            GradientInput(id="gradients"),
            *(CoilInput(**coils[id_], nominal=CoilNominalInput(**sold_as[id_])) for id_ in ids),
            StageInput(id="table", holds=("sample",)),
            SampleInput(id="sample"),
        ),
        edges=(
            *(FieldEdgeInput(source=one.id, target="sample") for one in magnet),
            FieldEdgeInput(source="gradients", target="sample"),
            *(RadioEdgeInput(source=id_, target="sample") for id_ in ids if "transmits" in sold_as[id_]),
            *(RadioEdgeInput(source="sample", target=id_) for id_ in ids if "receives" in sold_as[id_]),
        ),
    )


def ct_scanner(volume: dicom.Volume) -> RecordedWithInput:
    manufacturer, model, serial, _ = _system(volume)
    filter_, material = _said(volume, "FilterType"), _said(volume, "FilterMaterial")
    if filter_ and filter_.upper() in ("NONE", "NO FILTER"):
        filter_ = None
    nominal = FilterNominalInput(material=material) if material else None
    filters = [FilterInput(id="filter", label=filter_, nominal=nominal)] if filter_ or material else []
    turning = ("tube", *(one.id for one in filters), "detector")
    beam = (*turning[:-1], "sample", "detector")
    return RecordedWithInput(
        elements=(
            ConsoleInput(id="scanner", manufacturer=manufacturer, model=model, serial_number=serial),
            XrayTubeInput(id="tube"),
            *filters,
            GantryInput(id="gantry", holds=turning),
            StageInput(id="table", holds=("sample",)),
            SampleInput(id="sample"),
            DetectorInput(id="detector"),
        ),
        edges=tuple(XrayEdgeInput(source=one, target=other) for one, other in pairwise(beam)),
    )
