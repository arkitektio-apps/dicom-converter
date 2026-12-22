"""Holds what the converter writes against dcm2niix's own reading of the same files.

A reference is one image dcm2niix made (its sidecar, its affine, its b-values). Checked is what
is sent to mikro: the anchors, not the reader's internals.
"""

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

import app as M
import dicom

#: Our state's field -> the sidecar's key, and the factor to our unit.
MR = {
    "field_strength": ("MagneticFieldStrength", "T", 1),
    "imaging_frequency": ("ImagingFrequency", "MHz", 1),
    "repetition_time": ("RepetitionTime", "ms", 1000),
    "inversion_time": ("InversionTime", "ms", 1000),
    "flip_angle": ("FlipAngle", "deg", 1),
}
CT = {
    "tube_voltage": ("KVP", "kV", 1),
    "tube_current": ("XRayTubeCurrent", "mA", 1),
    "exposure_time": ("ExposureTime", "ms", 1000),
    "exposure": ("XRayExposure", "mA*s", 1),
    "slice_thickness": ("SliceThickness", "mm", 1),
}
SIDECAR = sorted(
    {key for key, _, _ in (MR | CT).values()}
    | {
        "Modality", "Manufacturer", "SeriesNumber", "SeriesDescription", "EchoTime", "ConvolutionKernel",
        "MRAcquisitionType", "InPlanePhaseEncodingDirectionDICOM", "ParallelReductionFactorInPlane",
        "PixelBandwidth", "EchoTrainLength", "NumberOfAverages", "PartialFourier", "SpoilingState", "MTState",
        "PulseSequenceType",
    }
)  # fmt: skip
#: MHz per tesla for hydrogen: a frequency in the wrong unit is nowhere near it.
LARMOR = 42.577


def amount(quantity: Any, unit: str) -> float | None:
    return None if quantity is None else float(quantity.to(unit).magnitude)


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


def disagreements(reference: dict[str, Any], volume: dicom.Volume) -> list[str]:
    said, out = reference["sidecar"], []
    data = M.data_array(volume)
    corner = data.isel(y=slice(0, 2), x=slice(0, 2))
    whole = M.CoordinateAnchorInput(
        axis_anchors=(),
        mr=M.mr_state(volume) if M.modality(volume) == "MR" else None,
        ct=M.ct_state(volume) if M.modality(volume) == "CT" else None,
    )
    state = whole.mr or whole.ct
    if state is None:
        return [f"no scanner state for {M.modality(volume)}"]

    for field, (key, unit, factor) in (MR if whole.mr else CT).items():
        ours = amount(getattr(state, field), unit)
        if key not in said:  # dcm2niix leaves out what it does not trust; ours is checked below
            continue
        if ours is None or not math.isclose(ours, said[key] * factor, rel_tol=1e-5, abs_tol=1e-6):
            out.append(f"{field}: {ours} {unit}, not {said[key] * factor:g}")

    if whole.ct:
        if "ConvolutionKernel" in said and state.convolution_kernel != said["ConvolutionKernel"]:
            out.append(f"convolution_kernel: {state.convolution_kernel}, not {said['ConvolutionKernel']}")
        return out

    field, frequency = amount(state.field_strength, "T"), amount(state.imaging_frequency, "MHz")
    if field and frequency and not math.isclose(frequency, field * LARMOR, rel_tol=0.05):
        out.append(f"imaging_frequency: {frequency} MHz is not hydrogen at {field} T")
    # Unsaid means not accelerated, and the reference says 1.
    if abs((state.in_plane_acceleration or 1) - said.get("ParallelReductionFactorInPlane", 1)) > 0.01:
        out.append(f"in_plane_acceleration: {state.in_plane_acceleration}, not {said['ParallelReductionFactorInPlane']}")
    kind = {"2D": "TWO_D", "3D": "THREE_D"}.get(said.get("MRAcquisitionType", ""))
    if kind and (state.acquisition is None or state.acquisition.value != kind):
        out.append(f"acquisition: {state.acquisition}, not {kind}")
    axis = {"ROW": "x", "COL": "y"}.get(said.get("InPlanePhaseEncodingDirectionDICOM", ""))
    if axis and (state.phase_encoding is None or state.phase_encoding.axis != axis):
        out.append(f"phase_encoding: {state.phase_encoding}, not {axis}")

    if "EchoTime" in said:
        channels = M.channel_anchors(volume, M.channel_specs(volume, corner, [corner]))
        echoes = [amount(a.mr.echo_time, "ms") for a in channels if a.mr] or [amount(state.echo_time, "ms")]
        if not any(e is not None and math.isclose(e, said["EchoTime"] * 1000, rel_tol=1e-4) for e in echoes):
            out.append(f"echo_time: {echoes} ms, not {said['EchoTime'] * 1000:g}")

    out.extend(train_disagreements(said, state))
    if "bval" in reference:
        out.extend(diffusion_disagreements(reference, volume, corner))
    return out


def train_disagreements(said: dict[str, Any], state: Any) -> list[str]:
    """The pulse train against what dcm2niix says of the sequence."""
    train, out = state.pulse_train, []
    steps = {kind: [s for s in train.steps if s.kind == kind] for kind in ("PREPARE", "REFOCUS", "READ", "SPOIL")}
    for read in steps["READ"]:
        # Philips rounds its own tag to whole hertz.
        bandwidth = amount(read.pixel_bandwidth, "Hz")
        if "PixelBandwidth" in said and not math.isclose(bandwidth or 0, said["PixelBandwidth"], rel_tol=2e-3):
            out.append(f"pixel_bandwidth: {bandwidth} Hz, not {said['PixelBandwidth']}")
        if "EchoTrainLength" in said and read.echo_train_length != said["EchoTrainLength"]:
            out.append(f"echo_train_length: {read.echo_train_length}, not {said['EchoTrainLength']}")
        if said.get("PartialFourier", 1) < 1 and read.partial_fourier is False:
            out.append("partial_fourier: said not to be, and it is")
    if "NumberOfAverages" in said and train.averages != said["NumberOfAverages"]:
        out.append(f"averages: {train.averages}, not {said['NumberOfAverages']}")
    if said.get("SpoilingState") is not None and bool(steps["SPOIL"]) != said["SpoilingState"]:
        out.append(f"spoiling: {bool(steps['SPOIL'])}, not {said['SpoilingState']}")
    transfer = any(s.preparation.value == "MAGNETIZATION_TRANSFER" for s in steps["PREPARE"])
    if said.get("MTState") is not None and transfer != said["MTState"]:
        out.append(f"magnetization transfer: {transfer}, not {said['MTState']}")
    sequence = said.get("PulseSequenceType", "")
    if ("Spin Echo" in sequence or "Gradient Echo" in sequence) and bool(steps["REFOCUS"]) != ("Spin Echo" in sequence):
        out.append(f"refocusing: {bool(steps['REFOCUS'])}, but it is a {sequence}")
    return out


def diffusion_disagreements(reference: dict[str, Any], volume: dicom.Volume, data: Any) -> list[str]:
    """Every weighted volume of the reference is a volume here, with its b-value and direction."""
    states = [M.mr_state(volume), *(anchor.mr for anchor in M.diffusion_anchors(volume, data))]
    ours = [(amount(s.diffusion.b_value, "s/mm**2"), s.diffusion.direction) for s in states if s and s.diffusion]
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
