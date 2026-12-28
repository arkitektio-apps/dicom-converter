"""How a series was recorded: the scanner's parts, and what they did.

A DICOM header says what the scanner was set to and rarely in which order it went through the
lines or views it read, whose raw data is gone by then. So the image's own axes were calculated
(a RECONSTRUCTION), and inside it:

    MR 2D   volumes > averages > repetitions, one per TR > slices > pulses, gradients, one read per echo
    MR 3D   volumes > averages > repetitions, one per TR > pulses, gradients, one read per echo
    CT      volumes > slices > one read of all projections; a spiral has no slices of its own

One read gives every line of a repetition loop nobody counted: what is not in the header stays out,
as a pulse that only follows from the sequence's name does.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from kanne.scalars import is_arbitrary_unit, parse_dimension, parse_unit
from mikro.api.schema import (
    ClaimInput,
    ClaimKind,
    HoldInput,
    HoldRole,
    MrNucleus,
    RawAxisInput,
    ReadInput,
    ReconstructedBy,
    ReconstructionInput,
    RecordedWithInput,
    SliceInput,
    ValueMeaningInput,
    ValueQuantity,
)

import dicom
from hardware import ct_scanner, receive_coil, scanner, transmit_coil
from quantity import qty
from recorded import (
    IN_TURN,
    MAX_LISTED,
    MEAN,
    UNKNOWN,
    Block,
    Fields,
    Set,
    Value,
    along,
    around,
    constant,
    grouped,
    listed,
    over,
    repeated,
    settings,
    word,
)

logger = logging.getLogger(__name__)

#: DICOM's patient frame is LPS, the world here RAS.
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])

#: The words of DICOM (0018,9032) and (0018,9302), which are also the ones mikro takes for the two claims.
TRAJECTORIES = frozenset({"RECTILINEAR", "RADIAL", "SPIRAL"})
CT_MODES = frozenset({"SEQUENCED", "SPIRAL", "CONSTANT_ANGLE", "STATIONARY", "FREE"})

FOURIER, PROJECTION = ReconstructedBy.FOURIER, ReconstructedBy.PROJECTION


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: RecordedWithInput | None = None
    recording: Block | ReconstructionInput | None = None
    started_at: datetime.datetime | None = None
    stated: tuple[ClaimInput, ...] | None = None


def recorded(volume: dicom.Volume, study: Sequence[dicom.Volume] = ()) -> Recorded:
    """``study``: every series converted with this one, for the scanner they share."""
    modality = str(volume.header.get("Modality", "")).upper()
    began = volume.began if volume.began is not None and volume.began.tzinfo is not None else None
    if modality == "MR":
        return Recorded(
            scanner(volume, study or [volume]),
            # A colour map drawn by the scanner is no read of its coils.
            None if volume.rgb else _mr(volume),
            began,
            _mr_claims(volume),
        )
    if modality == "CT":
        return Recorded(
            ct_scanner(volume),
            None if volume.rgb else _ct(volume),
            began,
            _ct_claims(volume),
        )
    return Recorded()


# ---- Reading a header ----


def _said(volume: dicom.Volume, keyword: str) -> Any:
    return dicom.find(volume.header, keyword)


def _number(volume: dicom.Volume, keyword: str) -> float | None:
    return dicom.number(_said(volume, keyword))


def _codes(volume: dicom.Volume, keyword: str) -> list[str]:
    """A tag of one or several words."""
    value = _said(volume, keyword)
    if value is None:
        return []
    return [str(item) for item in ([value] if isinstance(value, str) else value) if str(item).strip()]


def _text(volume: dicom.Volume, keyword: str) -> str | None:
    return ", ".join(_codes(volume, keyword)) or None


def _count(volume: dicom.Volume, *keywords: str) -> int | None:
    """The first of these tags that says how many: 0 says that nobody counted."""
    found = (_number(volume, keyword) for keyword in keywords)
    return next((int(number) for number in found if number and number >= 1), None)


def _claim(kind: ClaimKind, value: Value, **more: Any) -> list[ClaimInput]:
    return [] if value is None else [ClaimInput(kind=kind, value=value, **more)]


def _positive(volume: dicom.Volume, keyword: str, unit: str) -> Value:
    """A quantity some scanners write as 0 when they did not work it out."""
    value = _number(volume, keyword)
    return constant(qty(value, unit)) if value and value > 0 else None


def _held(fields: Fields, named: Fields | None = None) -> Fields:
    """A part's settings, less those the header does not have."""
    own = {name: constant(value) for name, value in fields.items() if value is not None}
    more = {name: constant(value) for name, value in (named or {}).items() if value is not None}
    return own | ({"named": more} if more else {})


# ---- MR ----

#: Enhanced files: the tag, and what each of its values prepared.
PREPARATIONS: dict[str, dict[str, tuple[HoldRole, ...]]] = {
    "T2Preparation": {"YES": (HoldRole.T2_PREPARATION,)},
    "SaturationRecovery": {"YES": (HoldRole.SATURATION_RECOVERY,)},
    "MagnetizationTransfer": {
        "ON_RESONANCE": (HoldRole.MAGNETIZATION_TRANSFER,),
        "OFF_RESONANCE": (HoldRole.MAGNETIZATION_TRANSFER,),
    },
    "SpatialPresaturation": {"SLAB": (HoldRole.SPATIAL_SATURATION,)},
    "SpectrallySelectedSuppression": {
        "FAT": (HoldRole.FAT_SUPPRESSION,),
        "WATER": (HoldRole.WATER_SUPPRESSION,),
        "FAT_AND_WATER": (HoldRole.FAT_SUPPRESSION, HoldRole.WATER_SUPPRESSION),
    },
    "BloodSignalNulling": {"YES": (HoldRole.BLOOD_SUPPRESSION,)},
    "Tagging": {"GRID": (HoldRole.TAGGING,), "LINE": (HoldRole.TAGGING,)},
}
#: Classic files: DICOM's codes in SequenceVariant and ScanOptions.
CODES = {"MTC": HoldRole.MAGNETIZATION_TRANSFER, "FS": HoldRole.FAT_SUPPRESSION}

#: What a sequence is, by DICOM's codes and by the words of enhanced files.
FAMILIES = {
    "SE": ("SPIN_ECHO",),
    "IR": ("INVERSION_RECOVERY",),
    "GR": ("GRADIENT_RECALLED",),
    "EP": ("ECHO_PLANAR",),
    "RM": ("RESEARCH",),
    "SPIN": ("SPIN_ECHO",),
    "GRADIENT": ("GRADIENT_RECALLED",),
    "BOTH": ("SPIN_ECHO", "GRADIENT_RECALLED"),
}
#: What the scanner did to the image after it was calculated, by the codes of ImageType.
CORRECTIONS = {
    "DIS2D": "distortion, in the plane",
    "DIS3D": "distortion, in the volume",
    "NORM": "receive sensitivity",
    "MOCO": "motion",
    "FIL": "filter",
}

MR_KINDS = {"scanner": "CONSOLE", "gradients": "GRADIENT", "table": "STAGE"}


def families(volume: dicom.Volume) -> tuple[str, ...]:
    codes = _codes(volume, "ScanningSequence") or _codes(volume, "EchoPulseSequence")
    if str(_said(volume, "EchoPlanarPulseSequence")) == "YES":
        codes = [*codes, "EP"]
    if str(_said(volume, "InversionRecovery")) == "YES":
        codes = [*codes, "IR"]
    return tuple(dict.fromkeys(family for code in codes for family in FAMILIES.get(code, ())))


def nucleus(volume: dicom.Volume) -> MrNucleus | None:
    """``1H`` (classic) or ``1H``/``H1`` (enhanced) as mikro names it."""
    said = str(_said(volume, "ResonantNucleus") or _said(volume, "ImagedNucleus") or "").upper()
    letters = "".join(c for c in said if c.isalpha())
    digits = "".join(c for c in said if c.isdigit())
    return MrNucleus.__members__.get(f"{letters}{digits}")


def _frequency(volume: dicom.Volume) -> str | None:
    """The tag is in MHz; UIH writes hertz into it. No scanner reaches 10 GHz."""
    value = _number(volume, "ImagingFrequency") or _number(volume, "TransmitterFrequency")
    return qty(value / 1e6 if value is not None and value > 10_000 else value, "MHz")


def _is_3d(volume: dicom.Volume) -> bool:
    return str(_said(volume, "MRAcquisitionType")) == "3D"


def _mr(volume: dicom.Volume) -> Block | ReconstructionInput:
    kinds = {**MR_KINDS, transmit_coil(volume): "COIL", receive_coil(volume): "COIL"}
    axes, gives = _k_space(volume)
    times, _, slices, *_ = volume.data.shape
    tr = _positive(volume, "RepetitionTime", "ms")
    averages = _number(volume, "NumberOfAverages")

    do: Any = _train(volume, gives, kinds)
    # Slices excited within one repetition took turns in it; those that took longer each had their own.
    own_turn = False
    if slices > 1 and not _is_3d(volume):
        offsets = volume.offsets
        within = _number(volume, "RepetitionTime")
        own_turn = offsets is not None and within is not None and float(offsets.max()) * 1000 >= within
        if not own_turn:
            do = _slices(volume, do, IN_TURN)
    # A volume per repetition, as in echo-planar series: then the volumes are the repetitions.
    several = averages is not None and averages >= 2
    paced = not own_turn and not several and _one_per_repetition(volume)
    if not paced:
        do = over_repetitions(do, tr)
    if own_turn:
        do = _slices(volume, do, None)
    if averages is not None and averages >= 2 and float(averages).is_integer():
        do = repeated("average", averages, do, combined=MEAN)

    technique = _text(volume, "ParallelAcquisitionTechnique")
    do = ReconstructionInput(
        axes=axes,
        method=None if technique in (None, "NONE", "OTHER") else technique,
        corrections=tuple(CORRECTIONS[code] for code in _codes(volume, "ImageType") if code in CORRECTIONS) or None,
        do=(do,) if not isinstance(do, tuple) else do,
        how=IN_TURN if isinstance(do, tuple) and len(do) > 1 else None,
    )
    if times > 1:
        do = over(["t"], do, every=tr) if paced else over(["t"], do, starts=_starts(volume))
    return around(_throughout(volume, averages), kinds, do)


def over_repetitions(do: Any, tr: Value) -> Block:
    """Once per TR, as often as it took: how the lines were shared out is not in a header."""
    return repeated("repetition", None, do, IN_TURN, every=tr)


def _slices(volume: dicom.Volume, do: Any, how: Any) -> Block:
    starts = None if volume.offsets is None else listed(volume.offsets, ["z"])
    # Slices are rarely gone through as they lie: without their times, nobody said how.
    return over(["z"], do, how, starts=starts, ordered=None if starts is not None else False)


def _starts(volume: dicom.Volume) -> Value:
    if volume.starts is None:
        return None
    if len(volume.starts) > MAX_LISTED:
        logger.warning("%s volumes are too many to say when each began", len(volume.starts))
        return None
    return listed(volume.starts, ["t"])


def _one_per_repetition(volume: dicom.Volume) -> bool:
    tr = _number(volume, "RepetitionTime")
    if volume.starts is None or not tr:
        return False
    gaps = np.diff(volume.starts) * 1000
    return bool(np.all(np.abs(gaps - tr) <= max(0.01 * tr, 10)))


def _throughout(volume: dicom.Volume, averages: float | None) -> Set:
    partial = str(_said(volume, "PartialFourier"))
    options = _codes(volume, "ScanOptions")
    fourier = {"YES": True, "NO": False}.get(partial) or ("PFP" in options or "PFF" in options or None)
    fractional = averages is not None and 0 < averages and not float(averages).is_integer()
    return {
        "scanner": _held(
            {"imaging_frequency": _frequency(volume), "nucleus": word(getattr(nucleus(volume), "value", None))},
            {
                "echo_train_length": _count(volume, "EchoTrainLength"),
                "partial_fourier": False if partial == "NO" else fourier,
                "averages": averages if fractional else None,
            },
        ),
        "table": _held({"patient_position": word(_text(volume, "PatientPosition"))}),
    }


def _k_space(volume: dicom.Volume) -> tuple[tuple[RawAxisInput, ...], tuple[str, ...]]:
    """What was read, and in which order one echo gives it: its frequencies last.

    ``ky`` became ``y``, whichever of the two was phase-encoded."""
    trajectory = str(_said(volume, "GeometryOfKSpaceTraversal"))
    shots = _count(volume, "NumberOfKSpaceTrajectories")
    slab = (
        [
            RawAxisInput(
                name="kz",
                becomes=("z",),
                by=FOURIER,
                size=_count(volume, "MRAcquisitionPhaseEncodingStepsOutOfPlane"),
                acceleration=_factor(_number(volume, "ParallelReductionFactorOutOfPlane")),
            )
        ]
        if _is_3d(volume)
        else []
    )
    if trajectory in ("RADIAL", "SPIRAL"):
        turn = "spoke" if trajectory == "RADIAL" else "interleaf"
        plane = [
            RawAxisInput(name=turn, becomes=("y", "x"), by=FOURIER, size=shots),
            RawAxisInput(name="sample", becomes=("y", "x"), by=FOURIER),
        ]
    else:
        phase = {"ROW": "x", "COL": "y", "COLUMN": "y"}.get(str(_said(volume, "InPlanePhaseEncodingDirection")), "y")
        matrix = [int(dicom.number(n) or 0) for n in _said(volume, "AcquisitionMatrix") or ()]
        factor = _factor(dicom.acceleration_of(volume.header))
        plane = [
            RawAxisInput(
                name=f"k{phase}",
                becomes=(phase,),
                by=FOURIER,
                size=_lines(volume, factor),
                acceleration=factor,
                reversed=dicom.phase_reversed(volume.header),
            ),
            RawAxisInput(
                name="ky" if phase == "x" else "kx",
                becomes=("y" if phase == "x" else "x",),
                by=FOURIER,
                size=_count(volume, "MRAcquisitionFrequencyEncodingSteps") or max(matrix[:2], default=0) or None,
            ),
        ]
    axes = (*slab, *plane)
    return axes, tuple(axis.name for axis in axes)


def _factor(value: float | None) -> float | None:
    return value if value is not None and value >= 1 else None


def _lines(volume: dicom.Volume, factor: float | None) -> int | None:
    """How many lines were really read. Of an accelerated scan the steps are those of a full one,
    but an echo-planar shot is all of them."""
    train = _count(volume, "EchoTrainLength")
    if factor is None or factor == 1:
        return _count(volume, "MRAcquisitionPhaseEncodingStepsInPlane", "NumberOfPhaseEncodingSteps")
    if "ECHO_PLANAR" in families(volume) and not _is_3d(volume) and train is not None and train > 1:
        return train
    return None


def _train(volume: dicom.Volume, gives: tuple[str, ...], kinds: dict[str, str]) -> tuple[Any, ...]:
    """One repetition: preparations, the excitation all times count from, gradients, echoes."""
    sends = transmit_coil(volume)

    def hold(role: HoldRole, held: Set, **more: Any) -> HoldInput:
        return HoldInput(role=role, settings=settings(held, kinds, bare=("COIL", "GRADIENT")), **more)

    steps: list[Any] = [
        hold(HoldRole.INVERSION, {sends: {}}, at=constant(qty(-time, "ms")) if time else None)
        for time in _inversions(volume)
    ]
    prepared = [hold(role, {sends: {}}) for role in _preparations(volume)]
    if prepared:
        steps.append(grouped(prepared, UNKNOWN))
    tipped = _excitation(volume, sends)
    steps.append(hold(HoldRole.EXCITATION, {sends: {}}, at=constant("0 ms"), stated=tipped))
    for role, (ways, came_to) in (
        (HoldRole.DIFFUSION, _weighting(volume)),
        (HoldRole.FLOW_ENCODING, _flow(volume)),
    ):
        if came_to:
            steps.append(hold(role, {"gradients": ways}, stated=came_to))
    steps += _echoes(volume, gives, kinds)
    spoiling = str(_said(volume, "Spoiling"))
    spoils: Set = {}
    if "RF" in spoiling:
        spoils[sends] = {}
    if "GRADIENT" in spoiling:
        spoils["gradients"] = {}
    if spoils:
        steps.append(hold(HoldRole.SPOILING, spoils))
    return tuple(steps)


def _inversions(volume: dicom.Volume) -> list[float | None]:
    """The inversion times, in ms; one that was stated without its time is None."""
    said = _said(volume, "InversionTimes") or _said(volume, "InversionTime")
    values = said if isinstance(said, (list, tuple)) or type(said).__name__ == "MultiValue" else [said]
    times = [time for time in map(dicom.number, values) if time]
    if times:
        return sorted(times, reverse=True)
    stated = str(_said(volume, "InversionRecovery")) == "YES" or "IR" in _codes(volume, "ScanningSequence")
    return [None] if stated else []


def _preparations(volume: dicom.Volume) -> list[HoldRole]:
    found: list[HoldRole] = []
    for keyword, meanings in PREPARATIONS.items():
        found.extend(meanings.get(str(_said(volume, keyword)), ()))
    codes = _codes(volume, "SequenceVariant") + _codes(volume, "ScanOptions")
    found.extend(meant for code, meant in CODES.items() if code in codes)
    if "SP" in _codes(volume, "ScanOptions"):  # in SequenceVariant the same letters are "spoiled"
        found.append(HoldRole.SPATIAL_SATURATION)
    return list(dict.fromkeys(found))


def _excitation(volume: dicom.Volume, coil: str) -> tuple[ClaimInput, ...] | None:
    """What the pulse came to: no header has the voltage the coil was given."""
    varies = {"Y": True, "N": False}.get(str(_said(volume, "VariableFlipAngleFlag")))
    return (
        *_claim(ClaimKind.FLIP_ANGLE, constant(qty(_said(volume, "FlipAngle"), "deg")), part=coil),
        # A 3D file's slice thickness is a partition's, not the slab's.
        *_claim(
            ClaimKind.SLICE_THICKNESS,
            None if _is_3d(volume) else _positive(volume, "SliceThickness", "mm"),
            part=coil,
        ),
        *_claim(ClaimKind.MULTIBAND_FACTOR, constant(multiband(volume)), part=coil),
        *_claim(ClaimKind.OTHER, constant(varies), part=coil, name="variable flip angle"),
    ) or None


def multiband(volume: dicom.Volume) -> int | None:
    """How many slices were excited at once, by their times where nobody says. None: not known."""
    if (stated := dicom.multiband_of(volume.header)) is not None:
        return stated
    if volume.offsets is None or _is_3d(volume):
        return None
    _, counts = np.unique(np.round(volume.offsets, 4), return_counts=True)
    return int(counts[0]) if len(set(counts)) == 1 else None


def _weighting(volume: dicom.Volume) -> tuple[Fields, list[ClaimInput]]:
    """Which way the gradients were on, in scanner RAS, and the b-value they came to, of each volume."""
    if not any(one is not None for one in volume.diffusion):
        return {}, []
    values = [None if one is None else one[0] for one in volume.diffusion]
    ways = [None if one is None or not one[0] else _ras(one[1]) for one in volume.diffusion]
    fields: Fields = {}
    if any(way is not None for way in ways):
        for index, axis in enumerate("xyz"):
            fields[f"direction_{axis}"] = _spelled([None if way is None else way[index] for way in ways], "t", None)
    return _held(fields), _claim(ClaimKind.B_VALUE, _spelled(values, "t", "s/mm**2"), part="gradients")


def _ras(vector: tuple[float, float, float] | None) -> np.ndarray | None:
    if vector is None:
        return None
    ras = LPS_TO_RAS @ np.asarray(vector, dtype=float)
    length = float(np.linalg.norm(ras))
    return np.clip(ras / length, -1, 1) if length > 0 else None


def _flow(volume: dicom.Volume) -> tuple[Fields, list[ClaimInput]]:
    fastest = _positive(volume, "VelocityEncodingMaximumValue", "cm/s")
    if fastest is None:
        return {}, []
    way = _said(volume, "VelocityEncodingDirection")
    ras = _ras(tuple(float(v) for v in way)) if way is not None and len(way) == 3 else None
    directions = {} if ras is None else {f"direction_{axis}": float(v) for axis, v in zip("xyz", ras)}
    return _held(directions), _claim(ClaimKind.VELOCITY_ENCODING, fastest, part="gradients")


def _echoes(volume: dicom.Volume, gives: tuple[str, ...], kinds: dict[str, str]) -> list[ReadInput]:
    """One read per echo, which makes every channel that is of it: magnitude and phase."""
    hears = receive_coil(volume)
    held = settings({hears: _held({"elements": word(_elements(volume))})}, kinds, bare=())
    came_to = _claim(ClaimKind.PIXEL_BANDWIDTH, _positive(volume, "PixelBandwidth", "Hz"), part=hears)
    echoes: dict[float | None, list[int]] = {}
    for channel, (_, echo) in enumerate(volume.channels):
        echoes.setdefault(echo or None, []).append(channel)
    if len(echoes) > 1:
        # A map the scanner made of the others has an echo time of 0, and no read of its own.
        echoes.pop(None, None)
    return [
        ReadInput(
            part=hears,
            gives=gives,
            into=into,
            at=constant(qty(echo, "ms")),
            settings=held or None,
            stated=came_to or None,
        )
        for echo, channels in sorted(echoes.items(), key=lambda one: one[0] or 0)
        for into in ([None] if len(volume.channels) == 1 else _positions("c", channels))
    ]


def _positions(axis: str, indices: list[int]) -> list[tuple[SliceInput, ...]]:
    """These positions as one stretch, or one by one where they are no regular one."""
    steps = set(np.diff(indices).tolist())
    if len(steps) > 1:
        return [(SliceInput(axis=axis, start=i, stop=i + 1),) for i in indices]
    step = steps.pop() if steps else 1
    return [(SliceInput(axis=axis, start=indices[0], stop=indices[-1] + 1, step=step if step > 1 else None),)]


def _elements(volume: dicom.Volume) -> str | None:
    """The coil's elements that were listened to."""
    siemens = dicom.private(volume.header, 0x0051, 0x100F, "text")
    if siemens:
        return str(siemens).split(":")[-1].strip() or None
    for shared in volume.header.get("SharedFunctionalGroupsSequence", [])[:1]:
        for coil in shared.get("MRReceiveCoilSequence", [])[:1]:
            used = [
                str(element.get("MultiCoilElementName"))
                for element in coil.get("MultiCoilDefinitionSequence", [])
                if element.get("MultiCoilElementUsed") == "YES" and element.get("MultiCoilElementName")
            ]
            return ";".join(used) or None
    return None


def _mr_claims(volume: dicom.Volume) -> tuple[ClaimInput, ...] | None:
    """What the scanner says of the whole: what it calls the sequence, and what it did to who was in it."""
    name = _text(volume, "PulseSequenceName") or _text(volume, "SequenceName")
    steady = _text(volume, "SteadyStatePulseSequence")
    trajectory = str(_said(volume, "GeometryOfKSpaceTraversal"))
    flow = _text(volume, "FlowCompensation")
    compensated = True if "FC" in _codes(volume, "ScanOptions") else None if flow is None else flow != "NONE"
    sequence = {
        None: name,
        "family": ", ".join(families(volume)) or None,
        "protocol": _text(volume, "ProtocolName"),
        "variant": _text(volume, "SequenceVariant"),
        "options": _text(volume, "ScanOptions"),
        "steady state": None if steady == "NONE" else steady,
    }
    return (
            *(claim for of, said in sequence.items() for claim in _claim(ClaimKind.SEQUENCE, word(said), of=of)),
            *_claim(ClaimKind.SLICE_THICKNESS, _positive(volume, "SliceThickness", "mm") if _is_3d(volume) else None),
            *_claim(ClaimKind.TRAJECTORY, word(trajectory if trajectory in TRAJECTORIES else None)),
            *_claim(ClaimKind.FLOW_COMPENSATED, constant(compensated)),
            *_claim(ClaimKind.SAR, _positive(volume, "SAR", "W/kg")),
            *_claim(ClaimKind.B1_RMS, _positive(volume, "B1rms", "uT")),
            *_claim(ClaimKind.DB_DT, _positive(volume, "dBdt", "T/s")),
        ) or None


# ---- CT ----

CT_KINDS = {
    "tube": "XRAY_TUBE",
    "gantry": "GANTRY",
    "table": "STAGE",
    "detector": "DETECTOR",
}


def _spelled(values: Sequence[float | None], axis: str, unit: str | None) -> Value:
    """One value per position: a constant where they are all the same."""
    if all(value is None for value in values):
        return None
    if len(set(values)) == 1:
        value = float(values[0])
        return constant(value if unit is None else qty(value, unit))
    if len(values) > MAX_LISTED:
        logger.warning("%s values along %s are too many to list", len(values), axis)
        return None
    return along(axis, values, unit)


def _per_slice(volume: dicom.Volume, keyword: str, unit: str) -> Value:
    """A tag of every slice's own file: it changes along the body where the scanner follows it."""
    return _spelled([dicom.number(dicom.find(source, keyword)) for source in volume.sources], "z", unit)


def _ct(volume: dicom.Volume) -> Block | ReconstructionInput:
    times, _, slices, *_ = volume.data.shape
    kind = str(_said(volume, "AcquisitionType"))
    is_view = "LOCALIZER" in _codes(volume, "ImageType") or kind == "CONSTANT_ANGLE"
    is_spiral = kind == "SPIRAL"
    exposed = _per_slice(volume, "ExposureTime", "ms")
    # A spiral's slices were calculated from the views of all of it: nothing read followed them.
    follows = is_spiral and getattr(exposed, "axes", None) is not None
    read: Callable[..., ReadInput] = lambda *gives: ReadInput(
        part="detector", gives=gives, duration=None if follows else exposed
    )
    do: Any
    if is_view:
        do = read("y", "x")
    else:
        algorithm = _text(volume, "ReconstructionAlgorithm")
        axes = [
            RawAxisInput(name="projection", becomes=("z", "y", "x") if is_spiral else ("y", "x"), by=PROJECTION),
            RawAxisInput(name="column", becomes=("y", "x"), by=PROJECTION),
        ]
        if is_spiral:
            axes.insert(1, RawAxisInput(name="row", becomes=("z",), by=PROJECTION))
        do = ReconstructionInput(
            axes=tuple(axes),
            method=algorithm,
            kernel=_text(volume, "ConvolutionKernel"),
            do=(read(*(axis.name for axis in axes)),),
        )
    if slices > 1 and (is_view or not is_spiral):
        do = over(["z"], do, ordered=False)
    if times > 1:
        do = over(["t"], do, starts=_starts(volume))
    turn = _number(volume, "RevolutionTime") or dicom.number(dicom.private(volume.header, 0x01F1, 0x1027, "text"))
    held: Set = {
        "tube": _held(
            {
                "voltage": _per_slice(volume, "KVP", "kV"),
                "current": _per_slice(volume, "XRayTubeCurrent", "mA"),
                "focal_spot": _positive(volume, "FocalSpots", "mm"),
                "current_modulation": word(_text(volume, "ExposureModulationType")),
            },
            {
                "generator_power": _positive(volume, "GeneratorPower", "kW"),
                "exposure_time": exposed if follows else None,
            },
        ),
        "gantry": _held(
            {
                "tilt": qty(_said(volume, "GantryDetectorTilt"), "deg"),
                "source_to_detector": _positive(volume, "DistanceSourceToDetector", "mm"),
                "source_to_isocenter": _positive(volume, "DistanceSourceToPatient", "mm"),
            },
            {
                "revolution_time": qty(turn, "s") if turn else None,
                "rotation_direction": word(_text(volume, "RotationDirection")),
            },
        ),
        "table": _held(
            {
                "patient_position": word(_text(volume, "PatientPosition")),
            },
            {
                "height": qty(_said(volume, "TableHeight"), "mm"),
                "speed": _positive(volume, "TableSpeed", "mm/s"),
            },
        ),
    }
    return around(held, CT_KINDS, do)


def _ct_claims(volume: dicom.Volume) -> tuple[ClaimInput, ...] | None:
    product = dicom.number(dicom.private(volume.header, 0x00E1, 0x1021, "text"))
    kind = str(_said(volume, "AcquisitionType"))
    return (
            *_claim(ClaimKind.ACQUISITION_MODE, word(kind if kind in CT_MODES else None)),
            *_claim(ClaimKind.TUBE_CHARGE, _per_slice(volume, "Exposure", "mA*s"), part="tube"),
            *_claim(ClaimKind.PITCH, constant(_number(volume, "SpiralPitchFactor") or None), part="table"),
            *_claim(ClaimKind.ROW_WIDTH, _positive(volume, "SingleCollimationWidth", "mm"), part="detector"),
            *_claim(ClaimKind.COLLIMATION, _positive(volume, "TotalCollimationWidth", "mm"), part="detector"),
            *_claim(ClaimKind.CT_DOSE_INDEX, _per_slice(volume, "CTDIvol", "mGy")),
            *_claim(ClaimKind.DOSE_LENGTH_PRODUCT, constant(qty(product, "mGy*cm")) if product else None),
            *_claim(ClaimKind.SLICE_THICKNESS, _positive(volume, "SliceThickness", "mm")),
        ) or None


# ---- What the values are ----

QUANTITIES = {
    "magnitude": ValueQuantity.MAGNITUDE,
    "phase": ValueQuantity.PHASE,
    "real": ValueQuantity.REAL,
    "imaginary": ValueQuantity.IMAGINARY,
    "field map": ValueQuantity.FIELD_MAP,
}


#: What each is measured in: a unit of the dimension of one of these. The server refuses another.
MEASURED_IN = {ValueQuantity.PHASE: ("rad",), ValueQuantity.FIELD_MAP: ("Hz", "T")}


def unit_of(quantity: ValueQuantity, said: object) -> str | None:
    """The unit a header names, where it is one, and one of this quantity: "US" and "normalized" are none."""
    if not isinstance(said, str):
        return None
    try:
        unit = parse_unit(said)
        dimension = parse_dimension(unit)
    except ValueError:
        return None
    units = MEASURED_IN.get(quantity)
    fits = units is None or is_arbitrary_unit(unit) or dimension in {parse_dimension(one) for one in units}
    return unit if fits else None


def meaning(volume: dicom.Volume, channel: int) -> ValueMeaningInput | None:
    """What a channel's numbers are. The unit only where the header says it."""
    if volume.rgb:
        return None
    unit = _text(volume, "RescaleType")
    if str(volume.header.get("Modality", "")).upper() == "CT":
        # Unstated it is Hounsfield, unless it is a view the scanner planned with.
        planned = "LOCALIZER" in _codes(volume, "ImageType")
        if unit == "HU" or (unit is None and not planned):
            return ValueMeaningInput(quantity=ValueQuantity.ATTENUATION, unit="HU")
        return None
    kind = QUANTITIES.get(volume.channels[channel][0])
    return kind and ValueMeaningInput(quantity=kind, unit=unit_of(kind, unit))
