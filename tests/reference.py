"""Holds what the converter writes against dcm2niix's own reading of the same files.

A reference is one image dcm2niix made (its sidecar, its affine, its b-values). Checked is what
is sent to mikro: the instrument, the recording and the claims, not the reader's internals.
"""

import json
import math
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from kanne.scalars import GenericQuantity

import app as M
import dicom
import dicom_recording as D

#: What we say -> the sidecar's key, and the factor to our unit.
MR = {
    "field_strength": ("MagneticFieldStrength", "T", 1),
    "imaging_frequency": ("ImagingFrequency", "MHz", 1),
    "repetition_time": ("RepetitionTime", "ms", 1000),
    "inversion_time": ("InversionTime", "ms", 1000),
    "flip_angle": ("FlipAngle", "deg", 1),
}
CT = {
    "voltage": ("KVP", "kV", 1),
    "current": ("XRayTubeCurrent", "mA", 1),
    "exposure_time": ("ExposureTime", "ms", 1000),
    "tube_charge": ("XRayExposure", "mA*s", 1),
    "slice_thickness": ("SliceThickness", "mm", 1),
}
SIDECAR = sorted(
    {key for key, _, _ in (MR | CT).values()}
    | {
        "Modality", "Manufacturer", "SeriesNumber", "SeriesDescription", "EchoTime", "ConvolutionKernel",
        "MRAcquisitionType", "InPlanePhaseEncodingDirectionDICOM", "ParallelReductionFactorInPlane",
        "PixelBandwidth", "EchoTrainLength", "NumberOfAverages", "PartialFourier", "SpoilingState", "MTState",
        "PulseSequenceType", "SliceTiming", "MultibandAccelerationFactor", "PhaseEncodingDirection",
    }
)  # fmt: skip
#: MHz per tesla for hydrogen: a frequency in the wrong unit is nowhere near it.
LARMOR = 42.577


#: dcm2niix's sign counts along its own image, whose rows run the other way.
REVERSED = {"i": False, "i-": True, "j": True, "j-": False}


def amounts(value: Any, unit: str | None = None) -> list[float | None]:
    """What a value of a recording says: one, or one per position of the axes it lists."""
    if value is None:
        return []
    if value.kind == "LIST":
        scale = 1.0 if unit is None else float(GenericQuantity(f"1 {value.unit}").to(unit).magnitude)
        return [None if n is None else n * scale for n in value.numbers]
    if unit is None:
        return [value.number]
    return [float(value.quantity.to(unit).magnitude)]


class Told:
    """What a series' instrument, recording and claims say, by what was asked."""

    def __init__(self, volume: dicom.Volume, study: Sequence[dicom.Volume] = ()) -> None:
        self.how = D.recorded(volume, study)
        self.blocks = list(self._under(self.how.recording)) if self.how.recording else []

    def _under(self, block: Any) -> Iterator[Any]:
        yield block
        for inner in getattr(block, "do", None) or ():
            yield from self._under(inner)

    def held(self, name: str) -> Any:
        """The one value a setting has in the whole recording, named ones included."""
        for block in self.blocks:
            for part in getattr(block, "settings", None) or ():
                if (value := getattr(part, name, None)) is not None:
                    return value
                for one in part.named or ():
                    if one.name == name:
                        return one.value
        return None

    def holds(self, role: str) -> list[Any]:
        return [b for b in self.blocks if b.kind == "HOLD" and b.role is not None and b.role.value == role]

    def reads(self) -> list[Any]:
        return [b for b in self.blocks if b.kind == "READ"]

    def loop(self, name: str) -> Any:
        """The loop of this name, or over this axis."""
        for block in self.blocks:
            if block.kind == "LOOP" and (block.name == name or any(one.axis == name for one in block.over or ())):
                return block
        return None

    def raw(self) -> tuple[Any, ...]:
        return next((block.axes for block in self.blocks if block.kind == "RECONSTRUCTION"), ())

    def kernel(self) -> str | None:
        return next((block.kernel for block in self.blocks if block.kind == "RECONSTRUCTION"), None)

    def claim(self, kind: str, of: str | None = None) -> Any:
        """What was stated of the whole recording, or of any hold or read in it."""
        everywhere = [*(self.how.stated or ())]
        for block in self.blocks:
            everywhere += getattr(block, "stated", None) or ()
        return next((c.value for c in everywhere if c.kind.value == kind and c.of == of), None)

    def said(self, kind: str, of: str | None = None) -> str:
        value = self.claim(kind, of)
        return "" if value is None else value.text

    def magnet(self) -> Any:
        parts = self.how.recorded_with.elements
        return next((part.nominal.field_strength for part in parts if part.kind == "MAGNET"), None)

    def paced(self) -> Any:
        """The repetition time: how often the innermost loop that keeps time turned."""
        return next((b.every for b in reversed(self.blocks) if b.kind == "LOOP" and b.every is not None), None)


def corners(affine: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """The outer voxel centres, in RAS millimetres."""
    ends = [(0, size - 1) for size in shape[:3]]
    points = np.array([(i, j, k, 1) for i in ends[0] for j in ends[1] for k in ends[2]], dtype=float)
    return (np.asarray(affine) @ points.T).T[:, :3]


def same_place(ours: np.ndarray, theirs: np.ndarray) -> bool:
    """The same box, whichever corner each file starts from."""
    distance = np.linalg.norm(ours[:, None] - theirs[None], axis=2)
    return bool(distance.min(axis=0).max() < 0.05 and distance.min(axis=1).max() < 0.05)


def ras(volume: dicom.Volume) -> np.ndarray:
    """``(x, y, z)`` -> RAS, by way of the affine that is sent."""
    affine = np.eye(4)
    sent = np.asarray(M.world_affine(volume.affine))  # (z, y, x) -> (S, A, R)
    affine[:3, :3] = sent[::-1, :3][:, ::-1]
    affine[:3, 3] = sent[::-1, 3]
    return affine


def directions(bvec: Any, affine: Any) -> np.ndarray:
    """FSL's directions are along the image's axes, the first mirrored in a right-handed image."""
    linear = np.asarray(affine)[:3, :3]
    along = np.asarray(bvec, dtype=float).copy()
    if np.linalg.det(linear) > 0:
        along[:, 0] *= -1
    return along @ (linear / np.linalg.norm(linear, axis=0)).T


def load_reference(sidecar: Path) -> dict[str, Any] | None:
    """One dcm2niix output as plain JSON; None for a sidecar without its image."""
    import nibabel as nib

    images = [path for path in (sidecar.with_suffix(".nii"), sidecar.with_suffix(".nii.gz")) if path.exists()]
    if not images:
        return None
    image = nib.load(images[0])
    said = json.loads(sidecar.read_text())
    out = {
        "name": sidecar.stem,
        "image": str(images[0]),
        "shape": [int(n) for n in image.shape],
        "affine": np.asarray(image.affine).round(5).tolist(),
        "sidecar": {key: said[key] for key in SIDECAR if key in said},
    }
    bval, bvec = sidecar.with_suffix(".bval"), sidecar.with_suffix(".bvec")
    if bval.exists() and bvec.exists():
        out["bval"] = np.loadtxt(bval, ndmin=1).tolist()
        out["bvec"] = np.loadtxt(bvec, ndmin=2).T.round(6).tolist()
    return out


def read(paths: Sequence[str]) -> tuple[list[dicom.Volume], list[str]]:
    """Every volume the converter makes, and the series it gives up on."""
    volumes, lost = [], []
    for group in dicom.group_series(dicom.read_headers(paths)):
        try:
            volumes.append(dicom.build_volume(group))
        except Exception as error:  # noqa: BLE001 -- the converter skips these too
            lost.append(f"#{group[0].get('SeriesNumber')} {group[0].get('SeriesDescription', '')}: {error}")
    return volumes, lost


def lies_in(reference: dict[str, Any], volume: dicom.Volume) -> bool:
    """Whether a volume is the reference's series at the reference's place."""
    if int(volume.header.get("SeriesNumber") or 0) != int(reference["sidecar"].get("SeriesNumber", -1)):
        return False
    _, _, z, y, x = volume.data.shape
    return same_place(corners(ras(volume), (x, y, z)), corners(np.asarray(reference["affine"]), reference["shape"]))


def problems(reference: dict[str, Any], volumes: Sequence[dicom.Volume]) -> list[str]:
    """How the volumes disagree with one reference image. Empty: one of them is it."""
    found = [disagreements(reference, volume) for volume in volumes if lies_in(reference, volume)]
    if not found:
        shapes = [tuple(v.data.shape) for v in volumes if v.header.get("SeriesNumber") == reference["sidecar"].get("SeriesNumber")]
        return [f"no volume lies where it does: {reference['shape']} against (t, c, z, y, x) {shapes}"]
    return min(found, key=len)  # studies in one folder reuse series numbers


def told(asked: str, unit: str, by: Told) -> list[float | None]:
    if asked == "field_strength":
        strength = by.magnet()
        return [] if strength is None else [float(strength.to(unit).magnitude)]
    if asked == "repetition_time":
        return amounts(by.paced(), unit)
    if asked == "inversion_time":
        return [-t for hold in by.holds("INVERSION") for t in amounts(hold.at, unit) if t is not None]
    if asked == "exposure_time":
        return amounts(by.held("exposure_time") or next((read.duration for read in by.reads()), None), unit)
    if asked in ("tube_charge", "slice_thickness", "flip_angle"):
        return amounts(by.claim(asked.upper()), unit)
    return amounts(by.held(asked), unit)


def disagreements(reference: dict[str, Any], volume: dicom.Volume) -> list[str]:
    said, out, by = reference["sidecar"], [], Told(volume)
    if by.how.recorded_with is None:
        return [f"nothing is known of a {M.modality(volume)} scanner"]
    is_mr = any(part.kind == "COIL" for part in by.how.recorded_with.elements)
    if by.how.recording is None:
        return [] if volume.rgb else ["no recording"]

    for asked, (key, unit, factor) in (MR if is_mr else CT).items():
        if key not in said:  # dcm2niix leaves out what it does not trust; ours is checked below
            continue
        ours = told(asked, unit, by)
        # A setting that changed along the body: dcm2niix tells one slice's.
        if not any(one is not None and math.isclose(one, said[key] * factor, rel_tol=1e-5, abs_tol=1e-6) for one in ours):
            out.append(f"{asked}: {ours} {unit}, not {said[key] * factor:g}")

    if not is_mr:
        if "ConvolutionKernel" in said and by.kernel() != said["ConvolutionKernel"]:
            out.append(f"kernel: {by.kernel()}, not {said['ConvolutionKernel']}")
        return out

    [field] = told("field_strength", "T", by) or [None]
    [frequency] = told("imaging_frequency", "MHz", by) or [None]
    if field and frequency and not math.isclose(frequency, field * LARMOR, rel_tol=0.05):
        out.append(f"imaging_frequency: {frequency} MHz is not hydrogen at {field} T")
    if "EchoTime" in said:
        echoes = [time for read in by.reads() for time in amounts(read.at, "ms")]
        if not any(e is not None and math.isclose(e, said["EchoTime"] * 1000, rel_tol=1e-4) for e in echoes):
            out.append(f"echo_time: {echoes} ms, not {said['EchoTime'] * 1000:g}")
    out.extend(k_space_disagreements(said, by))
    out.extend(slice_disagreements(said, by))
    out.extend(train_disagreements(said, by))
    if "bval" in reference:
        out.extend(diffusion_disagreements(reference, volume, by))
    return out


def k_space_disagreements(said: dict[str, Any], by: Told) -> list[str]:
    raw, out = {axis.name: axis for axis in by.raw()}, []
    kind = said.get("MRAcquisitionType")
    if kind and ("kz" in raw) != (kind == "3D"):
        out.append(f"raw axes: {list(raw)}, of a {kind} scan")
    phase = next((axis for name, axis in raw.items() if name != "kz"), None)
    if phase is None or not phase.name.startswith("k"):
        return out
    # Unsaid means not accelerated, and the reference says 1.
    if abs((phase.acceleration or 1) - said.get("ParallelReductionFactorInPlane", 1)) > 0.01:
        out.append(f"acceleration: {phase.acceleration}, not {said['ParallelReductionFactorInPlane']}")
    axis = {"ROW": "x", "COL": "y"}.get(said.get("InPlanePhaseEncodingDirectionDICOM", ""))
    if axis and phase.becomes != (axis,):
        out.append(f"phase encoding: along {phase.becomes}, not {axis}")
    if "PhaseEncodingDirection" in said and phase.reversed != REVERSED[said["PhaseEncodingDirection"]]:
        out.append(f"phase encoding: reversed {phase.reversed}, and it is {said['PhaseEncodingDirection']}")
    return out


def slice_disagreements(said: dict[str, Any], by: Told) -> list[str]:
    out, slices = [], by.loop("z")
    if "SliceTiming" in said and max(said["SliceTiming"]) > 0:
        ours = amounts(slices and slices.starts, "s")
        theirs = said["SliceTiming"]
        if not ours:
            out.append("slice times: none")
        # dcm2niix takes UIH's from a clock it rounds to 8 ms.
        elif len(ours) != len(theirs) or not any(np.allclose(ours, one, atol=0.016) for one in (theirs, theirs[::-1])):
            out.append(f"slice times: {np.round(ours, 3).tolist()}, not {np.round(theirs, 3).tolist()}")
    if "MultibandAccelerationFactor" in said:
        ours = amounts(by.claim("MULTIBAND_FACTOR"))
        if ours != [said["MultibandAccelerationFactor"]]:
            out.append(f"multiband: {ours}, not {said['MultibandAccelerationFactor']}")
    return out


def train_disagreements(said: dict[str, Any], by: Told) -> list[str]:
    """One repetition against what dcm2niix says of the sequence."""
    out = []
    # Philips rounds its own tag to whole hertz.
    [bandwidth] = amounts(by.claim("PIXEL_BANDWIDTH"), "Hz") or [None]
    if "PixelBandwidth" in said and not math.isclose(bandwidth or 0, said["PixelBandwidth"], rel_tol=2e-3):
        out.append(f"pixel_bandwidth: {bandwidth} Hz, not {said['PixelBandwidth']}")
    if "EchoTrainLength" in said and amounts(by.held("echo_train_length")) != [said["EchoTrainLength"]]:
        out.append(f"echo_train_length: {amounts(by.held('echo_train_length'))}, not {said['EchoTrainLength']}")
    partial = by.held("partial_fourier")
    if said.get("PartialFourier", 1) < 1 and partial is not None and partial.flag is False:
        out.append("partial_fourier: said not to be, and it is")
    if "NumberOfAverages" in said:
        loop = by.loop("average")
        averages = loop.times if loop else (amounts(by.held("averages")) or [1])[0]
        if averages != said["NumberOfAverages"]:
            out.append(f"averages: {averages}, not {said['NumberOfAverages']}")
    # Classic files only have a code for it, and no pulse of which one could say what it was.
    spoiled = bool(by.holds("SPOILING")) or "SP" in by.said("SEQUENCE", "variant").split(", ")
    if said.get("SpoilingState") is not None and spoiled != said["SpoilingState"]:
        out.append(f"spoiling: {spoiled}, not {said['SpoilingState']}")
    transfer = bool(by.holds("MAGNETIZATION_TRANSFER"))
    if said.get("MTState") is not None and transfer != said["MTState"]:
        out.append(f"magnetization transfer: {transfer}, not {said['MTState']}")
    sequence, family = said.get("PulseSequenceType", ""), by.said("SEQUENCE", "family")
    # Classic echo-planar files do not say that their echo is a gradient's.
    if ("Spin Echo" in sequence or "Gradient Echo" in sequence) and ("SPIN_ECHO" in family) != ("Spin Echo" in sequence):
        out.append(f"family: {family}, but it is a {sequence}")
    return out


def diffusion_disagreements(reference: dict[str, Any], volume: dicom.Volume, by: Told) -> list[str]:
    """Every weighted volume of the reference is a volume here, with its b-value and direction."""
    times = volume.data.shape[0]

    def each(name: str, unit: str | None = None) -> list[float | None]:
        values = amounts(by.claim("B_VALUE") if name == "b_value" else by.held(name), unit) or [None]
        return values if len(values) == times else values * times

    along = zip(each("direction_x"), each("direction_y"), each("direction_z"))
    ours = [(b, None if None in way else way) for b, way in zip(each("b_value", "s/mm**2"), along)]
    undirected = re.match("GE|CANON", str(volume.header.get("Manufacturer")))
    out, spare = [], list(ours)
    vectors = directions(reference["bvec"], reference["affine"])
    for index, (b, vector) in enumerate(zip(reference["bval"], vectors)):
        # Siemens' b=5 is dcm2niix's 0.
        matches = [entry for entry in spare if entry[0] is not None and abs(entry[0] - b) < (6 if b < 50 else 1)]
        length = float(np.linalg.norm(vector))
        if b > 50 and length > 0.5:
            # Theirs is in no frame we can be sure of, so it is left out.
            matches = [
                entry
                for entry in matches
                if (entry[1] is None and undirected)
                or (entry[1] is not None and np.dot(entry[1], vector / length) > 0.999)
            ]
        if matches:
            spare.remove(matches[0])
        else:
            out.append(f"diffusion volume {index}: none with b={b:g} along {vector.round(3).tolist()}")
    return out


def voxels_differ(reference: dict[str, Any], volumes: Sequence[dicom.Volume]) -> str | None:
    """Whether no volume holds the reference's first 3D image, voxel by voxel, at the same places."""
    import nibabel as nib

    image = nib.load(reference["image"])
    theirs = np.asanyarray(image.dataobj)
    theirs = theirs.reshape(*theirs.shape[:3], -1)[..., 0]
    if theirs.dtype.names:
        return None  # packed colour
    size = np.array(theirs.shape)
    seen = 0
    for volume in volumes:
        if int(volume.header.get("SeriesNumber") or 0) != int(reference["sidecar"].get("SeriesNumber", -1)):
            continue
        # Reference index -> world -> our index. Both are the same grid, so it is whole.
        step = np.linalg.inv(ras(volume)) @ np.asarray(image.affine)
        index = np.rint(step[:3, :3]).astype(int)
        start = np.rint(step[:3, 3]).astype(int)
        shape = np.array(volume.data.shape[:1:-1])
        end = start + index @ (size - 1)
        if (np.minimum(start, end) != 0).any() or (np.maximum(start, end) != shape - 1).any():
            continue
        seen += 1
        philips = "philips" in str(volume.header.get("Manufacturer")).lower()
        grid = np.indices(theirs.shape).reshape(3, -1)[:, :: max(1, theirs.size // 200_000)]
        x, y, z = index @ grid + start[:, None]
        wanted = theirs[tuple(grid)].astype(float)
        for t in range(volume.data.shape[0]):
            for c in range(volume.data.shape[1]):
                got = volume.data[t, c, z, y, x].astype(float)
                if philips:  # its private scale: the same image in other units
                    if np.corrcoef(got, wanted)[0, 1] > 0.99999:
                        return None
                elif np.allclose(got, wanted, atol=0.51 + 1e-4 * np.abs(wanted).max()):
                    return None
    return f"none of {seen} volumes on its grid holds its values"
