"""DICOM files -> volumes: series grouping, slice order, geometry and pixels. No mikro in here.

A volume is ``(t, c, z, y, x)`` with ``x`` the column index, ``y`` the row, ``z`` the slice
along the plane normal; ``affine`` maps ``(x, y, z)`` to patient LPS millimetres.
"""

from __future__ import annotations

import datetime
import logging
import math
import re
import struct
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

logger = logging.getLogger(__name__)

POSITION_TOLERANCE_MM = 1e-2


def first(value: Any) -> Any:
    """The first of a multi-valued element, or the value."""
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        return value[0] if len(value) else None
    return value


def number(value: Any) -> float | None:
    try:
        result = float(first(value))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def functional(ds: Any, frame: int, group: str, keyword: str) -> Any:
    """An enhanced multi-frame value: the frame's own group, else the shared one."""
    for sequence in (
        ds.get("PerFrameFunctionalGroupsSequence", [])[frame : frame + 1],
        ds.get("SharedFunctionalGroupsSequence", [])[:1],
    ):
        for item in sequence:
            for entry in item.get(group, []):
                if keyword in entry:
                    return entry[keyword].value
    return None


def find(ds: Any, keyword: str) -> Any:
    """A tag wherever a scanner put it: top level, else the first hit in the shared groups."""
    if keyword in ds:
        return ds[keyword].value
    for item in ds.get("SharedFunctionalGroupsSequence", [])[:1]:
        for element in item:
            if element.VR == "SQ":
                for entry in element.value:
                    if keyword in entry:
                        return entry[keyword].value
    return None


def private(ds: Any, group: int, element: int, kind: str) -> Any:
    """A private element that may arrive undecoded (unknown creator: raw bytes)."""
    if (group, element) not in ds:
        return None
    value = ds[group, element].value
    if isinstance(value, bytes):
        try:
            if kind == "floats":
                return list(np.frombuffer(value, dtype="<f8"))
            if kind == "float32":
                return float(np.frombuffer(value, dtype="<f4")[0])
            return value.decode("latin-1").strip("\x00 ")
        except (ValueError, IndexError):
            return None
    return value


def acceleration_of(ds: Any) -> float | None:
    """The in-plane parallel imaging factor: the standard tag, or where Siemens, UIH and GE put it."""
    standard = number(find(ds, "ParallelReductionFactorInPlane"))
    if standard is not None:
        return standard
    siemens = re.match(r"p(\d+)", str(private(ds, 0x0051, 0x1011, "text") or ""))
    if siemens:
        return float(siemens.group(1))
    uih = re.match(r"F:([\d.]+)", str(private(ds, 0x0065, 0x100D, "text") or ""))
    if uih:
        return float(uih.group(1))
    asset = number(private(ds, 0x0043, 0x1083, "text"))  # GE: the fraction acquired, per direction
    return round(1 / asset, 2) if asset else None


def moment(value: Any) -> datetime.datetime | None:
    """A DICOM DT: ``YYYYMMDDHHMMSS.FFFFFF``, with ``&ZZXX`` where the zone is stated."""
    match = re.fullmatch(r"(\d{14})(?:\.(\d{1,6})\d*)?([+-]\d{4})?", str(value or "").strip())
    if match is None:
        return None
    whole, fraction, zone = match.groups()
    try:
        return datetime.datetime.strptime(f"{whole}{fraction or '0'}{zone or ''}", f"%Y%m%d%H%M%S%f{'%z' if zone else ''}")
    except ValueError:
        return None


def acquired_at(ds: Any, frame: int | None = None) -> datetime.datetime | None:
    """When the data of one image began to be read, as far as the header knows."""
    if frame is not None:
        return moment(functional(ds, frame, "FrameContentSequence", "FrameAcquisitionDateTime"))
    zone = str(ds.get("TimezoneOffsetFromUTC") or "")
    day, time = (str(ds.get(keyword) or "").strip() for keyword in ("AcquisitionDate", "AcquisitionTime"))
    return (moment(f"{day}{time}{zone}") if day and time else None) or moment(ds.get("AcquisitionDateTime"))


def slice_offsets(ds: Any) -> list[float] | None:
    """When each tile of a Siemens mosaic was excited, in seconds from its first."""
    times = private(ds, 0x0019, 0x1029, "floats")
    if times is None:
        return None
    # A few are a hair below 0. One close to a whole day was read before the clock it counts from.
    said = [max(float(time), 0.0) / 1000 for time in ([times] if isinstance(times, (int, float)) else times)]
    return said if max(said, default=0) < 43_200 else None


def multiband_of(ds: Any) -> int | None:
    """How many slices GE excited at once, which it keeps to itself."""
    said = private(ds, 0x0043, 0x10B6, "text")
    first = number(first_of(said))
    return int(first) if first and first >= 1 else None


def first_of(value: Any) -> Any:
    """The first of several values, however they arrived."""
    return value.split("\\")[0] if isinstance(value, str) else first(value)


def phase_reversed(ds: Any) -> bool | None:
    """Whether phase encoding ran against its axis, where Siemens or GE say it."""
    maker = str(ds.get("Manufacturer", "")).upper()
    if (0x0029, 0x1010) in ds:
        from nibabel.nicom import csareader

        try:
            csa = csareader.get_csa_header(ds, "image")
            positive = csa and csareader.get_scalar(csa, "PhaseEncodingDirectionPositive")
        except (csareader.CSAReadError, struct.error, KeyError, ValueError, TypeError):
            return None
        return None if positive is None else not positive
    order = str(find(ds, "RectilinearPhaseEncodeReordering"))
    if order not in ("LINEAR", "REVERSE_LINEAR"):
        return None
    if maker.startswith("GE"):  # it counts them from the other end
        return order == "LINEAR"
    return order == "REVERSE_LINEAR" if maker.startswith("SIEMENS") else None


KINDS = {
    "M": "magnitude",
    "MAGNITUDE": "magnitude",
    "P": "phase",
    "PHASE": "phase",
    "PHASE MAP": "phase",
    "R": "real",
    "REAL": "real",
    "I": "imaginary",
    "IMAGINARY": "imaginary",
    "FIELD_MAP": "field map",
}


def kind_of(image_type: Any) -> str:
    """What a frame's values are (magnitude, phase, ...), read off its image type; '' when unsaid."""
    for value in image_type or []:
        if str(value) in KINDS:
            return KINDS[str(value)]
    return ""


@dataclass(frozen=True)
class Frame:
    """One 2D image: where it is, when, and how to read it."""

    path: str
    index: int | None  # frame of a multi-frame file, tile of a mosaic, None for a plain slice
    tiles: tuple[int, int] | None  # (rows, columns) of tiles in a mosaic, None for any other image
    position: tuple[float, float, float]
    kind: str
    echo_time: float | None
    b_value: float | None
    b_vector: tuple[float, float, float] | None  # patient LPS
    order: tuple[float, ...]
    slope: float
    intercept: float
    source: Any = None  # its file's header
    #: When its data began to be read.
    acquired: datetime.datetime | None = None
    #: The same in seconds from the first of its volume, where that is said by itself.
    offset: float | None = None


@dataclass
class Volume:
    header: Any  # the first file's dataset, pixels dropped
    data: np.ndarray  # (t, c, z, y, x)
    affine: np.ndarray  # 4x4, (x, y, z) index -> LPS mm
    channels: list[tuple[str, float | None]]  # per c: (kind, echo time in ms)
    diffusion: list[tuple[float, tuple[float, float, float] | None] | None]  # per t
    rescaled: bool
    rgb: bool
    positioned: bool  # False: no patient position, the affine is pixel spacing alone
    files: int
    #: Per z: the header of its first image.
    sources: list[Any] = field(default_factory=list)
    #: When the first data was read, and per t the seconds until its volume began.
    began: datetime.datetime | None = None
    starts: np.ndarray | None = None
    #: Per z, seconds from its volume's beginning, where every volume went the same way.
    offsets: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


def read_headers(paths: Iterable[str]) -> list[Any]:
    """Every readable DICOM image header among ``paths``; anything else is skipped."""
    headers = []
    for path in paths:
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except (InvalidDicomError, OSError, ValueError, AttributeError):
            continue
        if "Rows" not in ds or "Columns" not in ds:
            continue  # a DICOMDIR, a report, a presentation state
        ds.filename = path
        headers.append(ds)
    return headers


def orientation_of(ds: Any) -> tuple[float, ...] | None:
    value = ds.get("ImageOrientationPatient")
    if value is None and "PerFrameFunctionalGroupsSequence" in ds:
        value = functional(ds, 0, "PlaneOrientationSequence", "ImageOrientationPatient")
    return tuple(round(float(v), 4) for v in value) if value is not None else None


def group_series(headers: Sequence[Any]) -> list[list[Any]]:
    """One group per series, split again where a series mixes grids (a three-plane localizer)."""
    groups: dict[tuple, list[Any]] = defaultdict(list)
    for ds in headers:
        key = (str(ds.get("SeriesInstanceUID", "")), int(ds.Rows), int(ds.Columns), orientation_of(ds))
        groups[key].append(ds)
    return sorted(groups.values(), key=lambda g: (number(g[0].get("SeriesNumber")) or 0, g[0].filename))


def diffusion_of(ds: Any, frame: int | None) -> tuple[float | None, tuple[float, float, float] | None]:
    """The b-value and its direction in patient LPS, from the standard tags or Siemens' and GE's own."""
    if frame is not None:
        b = number(functional(ds, frame, "MRDiffusionSequence", "DiffusionBValue"))
        vector = None
        for item in ds.PerFrameFunctionalGroupsSequence[frame].get("MRDiffusionSequence", []):
            for direction in item.get("DiffusionGradientDirectionSequence", []):
                vector = direction.get("DiffusionGradientOrientation")
        return b, tuple(float(v) for v in vector) if vector is not None else None
    b = number(ds.get("DiffusionBValue"))
    vector = ds.get("DiffusionGradientOrientation")
    if b is None:  # Siemens
        b = number(private(ds, 0x0019, 0x100C, "text"))
        vector = private(ds, 0x0019, 0x100E, "floats")
    if b is None:
        b, vector = csa_diffusion(ds)
    if b is None:  # Philips; "I" is isotropic, a trace image: no direction
        b = number(private(ds, 0x2001, 0x1003, "float32"))
        parts = [number(private(ds, 0x2005, element, "float32")) for element in (0x10B0, 0x10B1, 0x10B2)]
        if str(private(ds, 0x2001, 0x1004, "text")) != "I" and None not in parts and any(parts):
            vector = parts
    if b is None:  # UIH: the direction is along the image's own axes
        b = number(private(ds, 0x0065, 0x1009, "floats"))
        vector = private(ds, 0x0065, 0x1037, "floats")
        if vector is not None and len(vector) == 3:
            row, column, *_ = geometry(ds)
            vector = list(np.stack([row, column, np.cross(row, column)], axis=1) @ np.asarray(vector, dtype=float))
    if b is None and (0x0043, 0x1039) in ds:  # GE: no patient-frame direction
        b = number(private(ds, 0x0043, 0x1039, "text"))
        b = b % 100000 if b is not None else None
        vector = None
    if vector is not None and len(vector) == 3:
        return b, (float(vector[0]), float(vector[1]), float(vector[2]))
    return b, None


def csa_diffusion(ds: Any) -> tuple[float | None, list[float] | None]:
    """Older Siemens files say the b-value in their CSA header only."""
    if (0x0029, 0x1010) not in ds:
        return None, None
    from nibabel.nicom import csareader

    try:
        csa = csareader.get_csa_header(ds, "image")
        if csa is None:
            return None, None
        return number(csareader.get_scalar(csa, "B_value")), csareader.get_vector(csa, "DiffusionGradientDirection", 3)
    except (csareader.CSAReadError, struct.error, KeyError, ValueError, TypeError):
        return None, None


def uih_tiles(ds: Any) -> list[Frame] | None:
    """A UIH volume packed into one image ("VFRAME"): its private sequence places every tile."""
    if "VFRAME" not in [str(v) for v in ds.get("ImageType", [])]:
        return None
    if (0x0065, 0x1051) not in ds:
        raise ValueError("a UIH volume in one image, without the sequence that places its slices")
    slices = list(ds[0x0065, 0x1051].value)
    columns = math.ceil(math.sqrt(len(slices)))
    rows = math.ceil(len(slices) / columns)
    if ds.Rows % rows or ds.Columns % columns:
        raise ValueError(f"a UIH volume of {len(slices)} slices does not tile {ds.Rows} x {ds.Columns}")
    b, vector = diffusion_of(ds, None)
    return [
        Frame(
            path=ds.filename,
            index=k,
            tiles=(rows, columns),
            position=tuple(float(v) for v in item.ImagePositionPatient),
            kind=kind_of(ds.get("ImageType")),
            echo_time=number(ds.get("EchoTime")),
            b_value=b,
            b_vector=vector,
            order=(number(ds.get("AcquisitionNumber")) or 0.0, number(ds.get("InstanceNumber")) or 0.0),
            slope=number(ds.get("RescaleSlope")) or 1.0,
            intercept=number(ds.get("RescaleIntercept")) or 0.0,
            source=ds,
            acquired=acquired_at(item),
        )
        for k, item in enumerate(slices)
    ]


def mosaic_frames(ds: Any) -> list[Frame] | None:
    """A Siemens mosaic as its tiles; origin and slice step come from nibabel's CSA reader."""
    if "MOSAIC" not in [str(v) for v in ds.get("ImageType", [])]:
        return None
    from nibabel.nicom import dicomwrappers

    wrapper = dicomwrappers.wrapper_from_data(ds)
    if not getattr(wrapper, "is_mosaic", False):
        return None
    count = int(wrapper.image_shape[2])
    affine = np.asarray(wrapper.affine, dtype=float)
    origin, step = affine[:3, 3], affine[:3, 2]
    b, vector = diffusion_of(ds, None)
    order = (number(ds.get("AcquisitionNumber")) or 0.0, number(ds.get("InstanceNumber")) or 0.0)
    offsets = slice_offsets(ds)
    if offsets is None or len(offsets) < count:
        offsets = [None] * count
    acquired = acquired_at(ds)
    return [
        Frame(
            path=ds.filename,
            index=k,
            tiles=(int(wrapper.mosaic_size), int(wrapper.mosaic_size)),
            position=tuple(origin + k * step),
            kind=kind_of(ds.get("ImageType")),
            echo_time=number(ds.get("EchoTime")),
            b_value=b,
            b_vector=vector,
            order=order,
            slope=number(ds.get("RescaleSlope")) or 1.0,
            intercept=number(ds.get("RescaleIntercept")) or 0.0,
            source=ds,
            acquired=acquired,
            offset=offsets[k],
        )
        for k in range(count)
    ]


def frames_of(ds: Any) -> list[Frame]:
    tiles = uih_tiles(ds) or mosaic_frames(ds)
    if tiles is not None:
        return tiles
    if "PerFrameFunctionalGroupsSequence" in ds:
        frames = []
        for index in range(int(ds.get("NumberOfFrames", 1))):
            position = functional(ds, index, "PlanePositionSequence", "ImagePositionPatient")
            if position is None:
                continue
            b, vector = diffusion_of(ds, index)
            stack = functional(ds, index, "FrameContentSequence", "TemporalPositionIndex")
            frames.append(
                Frame(
                    path=ds.filename,
                    index=index,
                    tiles=None,
                    position=tuple(float(v) for v in position),
                    kind=kind_of(functional(ds, index, "MRImageFrameTypeSequence", "FrameType") or ds.get("ImageType")),
                    echo_time=number(functional(ds, index, "MREchoSequence", "EffectiveEchoTime")),
                    b_value=b,
                    b_vector=vector,
                    order=(number(stack) or 0.0, float(index)),
                    slope=number(functional(ds, index, "PixelValueTransformationSequence", "RescaleSlope")) or 1.0,
                    intercept=number(functional(ds, index, "PixelValueTransformationSequence", "RescaleIntercept"))
                    or 0.0,
                    source=ds,
                    acquired=acquired_at(ds, index),
                )
            )
        return frames
    position = ds.get("ImagePositionPatient")
    b, vector = diffusion_of(ds, None)
    return [
        Frame(
            path=ds.filename,
            index=None,
            tiles=None,
            # No position at all (a secondary capture): stacked by instance number.
            position=tuple(float(v) for v in position)
            if position is not None
            else (0.0, 0.0, number(ds.get("InstanceNumber")) or 0.0),
            kind=kind_of(ds.get("ImageType")),
            echo_time=number(ds.get("EchoTime")),
            b_value=b,
            b_vector=vector,
            order=(
                number(ds.get("TemporalPositionIdentifier")) or 0.0,
                number(ds.get("AcquisitionNumber")) or 0.0,
                number(ds.get("InstanceNumber")) or 0.0,
            ),
            slope=number(ds.get("RescaleSlope")) or 1.0,
            intercept=number(ds.get("RescaleIntercept")) or 0.0,
            source=ds,
            acquired=acquired_at(ds),
        )
    ]


def geometry(ds: Any) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Row direction, column direction, column spacing, row spacing and a fallback slice step."""
    cosines = ds.get("ImageOrientationPatient")
    spacing = ds.get("PixelSpacing") or ds.get("ImagerPixelSpacing")
    thickness = number(ds.get("SpacingBetweenSlices")) or number(ds.get("SliceThickness"))
    if "PerFrameFunctionalGroupsSequence" in ds:
        cosines = cosines or functional(ds, 0, "PlaneOrientationSequence", "ImageOrientationPatient")
        spacing = spacing or functional(ds, 0, "PixelMeasuresSequence", "PixelSpacing")
        thickness = (
            thickness
            or number(functional(ds, 0, "PixelMeasuresSequence", "SpacingBetweenSlices"))
            or number(functional(ds, 0, "PixelMeasuresSequence", "SliceThickness"))
        )
    if cosines is None:
        cosines = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    values = [float(v) for v in cosines]
    row_spacing, column_spacing = (float(spacing[0]), float(spacing[1])) if spacing is not None else (1.0, 1.0)
    return np.array(values[:3]), np.array(values[3:]), column_spacing, row_spacing, thickness or 1.0


class _Pixels:
    """Decoded pixel arrays, one file at a time (a mosaic or multi-frame file is read once)."""

    def __init__(self) -> None:
        self._path: str | None = None
        self._array: np.ndarray | None = None

    def frame(self, frame: Frame) -> np.ndarray:
        if frame.path != self._path:
            self._array = pydicom.dcmread(frame.path).pixel_array
            self._path = frame.path
        array = self._array
        assert array is not None
        if frame.tiles:
            assert frame.index is not None
            rows, columns = array.shape[0] // frame.tiles[0], array.shape[1] // frame.tiles[1]
            r, c = divmod(frame.index, frame.tiles[1])
            return array[r * rows : (r + 1) * rows, c * columns : (c + 1) * columns]
        return array if frame.index is None or array.ndim == 2 else array[frame.index]


#: Slice times that moved no more than this from one volume to the next, in seconds, are the same.
SAME_TIME = 0.006
#: A clock of whole seconds tells volumes apart that are at least this far from each other, in seconds.
COARSE = 10


def timing(
    frames: Sequence[Sequence[Frame]],
) -> tuple[datetime.datetime | None, np.ndarray | None, np.ndarray | None]:
    """Of the images ``[z][t]``: when the first began, when each volume did, and each slice in it.

    A time every image has alike is the series', and says nothing of either."""
    offsets = np.array([[np.nan if f.offset is None else f.offset for f in row] for row in frames]).T  # (t, z)
    stated = offsets[~np.isnan(offsets).any(axis=1)]
    moments = [[f.acquired for f in row] for row in frames]
    known = [one for row in moments for one in row if one is not None]
    began = starts = None
    if known and len(known) == sum(map(len, moments)):
        began = min(known)
        seconds = np.array([[(one - began).total_seconds() for one in row] for row in moments]).T
        starts = seconds.min(axis=1)
        whole = all(one.microsecond == 0 for one in known)
        if not len(stated) and not whole:
            stated = seconds - starts[:, None]
        if np.ptp(starts) == 0 or (whole and np.diff(np.sort(starts)).min() < COARSE):
            starts = None
    if len(stated) > 1 and np.ptp(stated, axis=0).max() > SAME_TIME and frames[0][0].offset is not None:
        stated = stated[1:]  # Siemens counts some slices of a run's first volume from elsewhere
    if not len(stated) or np.ptp(stated, axis=0).max() > SAME_TIME or np.ptp(stated) == 0:
        return began, starts, None
    return began, starts, np.median(stated, axis=0)


def build_volume(headers: Sequence[Any]) -> Volume:
    """One group of `group_series` as a volume. Raises ValueError for a stack that is not a grid."""
    ds = headers[0]
    row, column, column_spacing, row_spacing, fallback_step = geometry(ds)
    normal = np.cross(row, column)
    frames = [frame for header in headers for frame in frames_of(header)]
    if not frames:
        raise ValueError("no image frames")
    notes: list[str] = []

    # Slices are the distinct positions along the normal; the rest at a position are repeats.
    depths: dict[int, list[Frame]] = defaultdict(list)
    for frame in frames:
        depths[round(float(np.dot(frame.position, normal)) / POSITION_TOLERANCE_MM)].append(frame)
    keys = sorted(depths)
    repeats = len(depths[keys[0]])
    if any(len(depths[key]) != repeats for key in keys):
        raise ValueError(
            f"not a regular stack: {len(keys)} slice positions hold between "
            f"{min(len(v) for v in depths.values())} and {max(len(v) for v in depths.values())} images"
        )

    # A channel is one kind of value at one echo; what repeats beyond that is time.
    def channel(frame: Frame) -> tuple[str, float]:
        return (frame.kind, frame.echo_time or 0.0)

    for key in keys:
        depths[key].sort(key=lambda f: (channel(f), f.order))

    reference = depths[keys[0]]
    distinct = sorted({channel(f) for f in reference})
    channels = len(distinct) if repeats % len(distinct) == 0 else 1
    times = repeats // channels

    pixels = _Pixels()
    sample = pixels.frame(reference[0])
    rgb = sample.ndim == 3
    if rgb and repeats != 1:
        raise ValueError("colour images repeated at one position are not handled")
    scaled = any((f.slope, f.intercept) != (1.0, 0.0) for f in frames)
    whole = all(f.slope == 1.0 and float(f.intercept).is_integer() for f in frames)
    dtype = np.dtype(np.int32) if scaled and whole else np.dtype(np.float32) if scaled else sample.dtype

    samples = sample.shape[2] if rgb else channels
    data = np.empty((times, samples, len(keys), sample.shape[0], sample.shape[1]), dtype=dtype)
    for z, key in enumerate(keys):
        for position, frame in enumerate(depths[key]):
            plane = pixels.frame(frame)
            if rgb:
                data[0, :, z] = np.moveaxis(plane, -1, 0)
                continue
            if scaled:
                plane = plane.astype(dtype) * dtype.type(frame.slope) + dtype.type(frame.intercept)
            # Sorted channel first, then time: position = channel * times + time.
            data[position % times, position // times, z] = plane
    if scaled and whole and data.min() >= np.iinfo(np.int16).min and data.max() <= np.iinfo(np.int16).max:
        data = data.astype(np.int16)

    origin = np.array(reference[0].position, dtype=float)
    if len(keys) > 1:
        last = np.array(depths[keys[-1]][0].position, dtype=float)
        step = (last - origin) / (len(keys) - 1)
        gaps = np.diff([k * POSITION_TOLERANCE_MM for k in keys])
        if gaps.max() - gaps.min() > 0.01 * abs(gaps.mean()) + 2 * POSITION_TOLERANCE_MM:
            notes.append(f"irregular slice spacing ({gaps.min():g} to {gaps.max():g} mm); the mean is used")
    else:
        step = normal * fallback_step
    affine = np.eye(4)
    affine[:3, 0] = row * column_spacing
    affine[:3, 1] = column * row_spacing
    affine[:3, 2] = step
    affine[:3, 3] = origin

    by_time = reference[:times]
    began, starts, offsets = timing([depths[key][:times] for key in keys])
    # GE writes a zero b-value on scans that are not diffusion at all.
    weighted = any((f.b_value or 0.0) > 0.0 for f in by_time)
    return Volume(
        header=ds,
        data=data,
        affine=affine,
        channels=[(f.kind, f.echo_time) for f in reference[::times]]
        if channels > 1
        else [(reference[0].kind, reference[0].echo_time)],
        diffusion=[(f.b_value, f.b_vector) if weighted and f.b_value is not None else None for f in by_time],
        rescaled=scaled,
        rgb=rgb,
        positioned=ds.get("ImagePositionPatient") is not None
        or reference[0].tiles is not None
        or functional(ds, 0, "PlanePositionSequence", "ImagePositionPatient") is not None,
        files=len(headers),
        sources=[depths[key][0].source for key in keys],
        began=began,
        starts=starts,
        offsets=offsets,
        notes=notes,
    )
