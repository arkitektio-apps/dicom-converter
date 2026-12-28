"""Convert DICOM (one file, or a zip of a study) into one pyramided ``ArrayDataset`` per series.

Slices are stacked along the plane normal and placed in the patient frame by an affine edge;
the tags become the scanner and the recording made with it, chosen by ``Modality``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import xarray as xr
from arkitekt import App, DescriptorOperator, Requires, Task, run
from mikro import Mikro, build_pyramid, canonical, scales_from, space_3d
from mikro.api.schema import (
    ArrayDataset,
    AxisAnchorInput,
    Blending,
    ColorMap,
    CoordinateAnchorInput,
    DefaultDisplayInput,
    DimensionPartInput,
    Entity,
    Event,
    File,
    InstanceVerb,
    LabelInput,
    MentionSourceInput,
    PartKind,
    PlacementValidity,
    PreferredView,
    ProjectionMode,
    Scene,
    SourceFileInput,
    ValueHistogramInput,
    ValueRelation,
)
from mikro.arkitekt.specs import EXTENSION
from mikro.inputs.render import FALLBACK_COLORS, RGB_PRIMARIES, composite_graph, rgba
from mikro.pyramid import axes_for

import deid
import dicom
from dicom_recording import LPS_TO_RAS, meaning, recorded
from logos import declare_logos, logo_of
from recorded import text

logger = logging.getLogger(__name__)

# The version of the app. A release is the commit tagged with it (v1.2.3).
__version__ = "1.1.1"

app = App(
    "dicom-converter",
    __version__,
    description=(
        "Converts DICOM series (MR, CT) into pyramided mikro datasets, with their "
        "scanner and how it recorded them, placed in the patient frame by the files' own geometry."
    ),
    author="jhnnsrs",
)
app.register_client(Mikro)
declare_logos(app)


WORLD_AXES = ("z", "y", "x")

AXIS_LONG_NAMES = {"t": "time", "c": "channel", "z": "slice", "y": "row", "x": "column"}

# Above this per channel the histogram comes from the coarsest pyramid level.
HISTOGRAM_BUDGET_BYTES = 256 * 1024 * 1024

PROJECTIONS = {
    "mip": ProjectionMode.MIP,
    "attenuated_mip": ProjectionMode.ATTENUATED_MIP,
    "volume": ProjectionMode.VOLUME,
    "isosurface": ProjectionMode.ISOSURFACE,
}

REDUCTIONS = ("max", "mean", "sum", "min", "nearest")

# Reverses (x, y, z) <-> (z, y, x).
REVERSE = np.eye(3)[::-1]

# Tags that name a person or a place: left out of the kept header unless asked for.
IDENTIFYING = frozenset(
    {
        "AccessionNumber", "InstitutionName", "InstitutionAddress", "InstitutionalDepartmentName",
        "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName", "PhysiciansOfRecord",
        "NameOfPhysiciansReadingStudy", "RequestingPhysician", "StudyID", "OtherPatientIDs",
    }
)  # fmt: skip


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def number(value: Any) -> float | None:
    return dicom.number(value)


def tag(volume: dicom.Volume, keyword: str) -> Any:
    return dicom.find(volume.header, keyword)


def jsonable(value: Any) -> Any:
    if isinstance(value, (list, tuple)) or type(value).__name__ == "MultiValue":
        return [jsonable(item) for item in value]
    if isinstance(value, bytes):
        return None
    if isinstance(value, (int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    # Text stays text: the time 083015 and the ID 0012 are not numbers.
    return str(value)


def header_json(volume: dicom.Volume, file: File, identifying: bool) -> str:
    """The first file's tags: no pixels, no private or nested elements, no patient unless asked."""
    kept: dict[str, Any] = {}
    for element in volume.header:
        if element.tag.is_private or not element.keyword or element.VR in ("SQ", "OB", "OW", "OF", "OD", "UN"):
            continue
        named = element.tag.group == 0x0010 or element.VR == "PN" or element.keyword in IDENTIFYING
        if named and not identifying:
            continue
        kept[element.keyword] = jsonable(element.value)
    return json.dumps(
        {
            "source_file": file.name,
            "source_file_id": str(file.id),
            "files": volume.files,
            "affine_lps": volume.affine.tolist(),
            "array_axes": {"z": "slice", "y": "row", "x": "column"},
            "world_axes": {"z": "superior", "y": "anterior", "x": "right"},
            "notes": volume.notes,
            "header": kept,
        }
    )


def series_identifiers(volumes: Sequence[dicom.Volume]) -> list[str]:
    """What names each volume within its file: its series UID, hashed, and which volume of that
    series it is (a series that mixes grids makes several)."""
    seen: dict[str, int] = {}
    names = []
    for volume in volumes:
        name = uid_hash(text(tag(volume, "SeriesInstanceUID")))
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}:{seen[name]}")
    return names


# ---------------------------------------------------------------------------
# The array
# ---------------------------------------------------------------------------


def data_array(volume: dicom.Volume) -> xr.DataArray:
    """``(t, c, z, y, x)``; a single time point has no ``t`` (no one-stop slider)."""
    data = xr.DataArray(volume.data, dims=("t", "c", "z", "y", "x"))
    if data.sizes["t"] == 1:
        data = data.squeeze("t", drop=True)
    return canonical(data)


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------


def world_affine(affine: Any) -> list[list[float]]:
    """The 4x4 ``(x, y, z) -> LPS`` affine as the 3x4 over ``(z, y, x) -> (S, A, R)``."""
    matrix = np.asarray(affine, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("The affine is not a finite 4x4")
    linear = REVERSE @ LPS_TO_RAS @ matrix[:3, :3] @ REVERSE
    translation = REVERSE @ LPS_TO_RAS @ matrix[:3, 3]
    return np.hstack([linear, translation[:, None]]).tolist()


@dataclass(frozen=True)
class Placement:
    space: str
    affine: list[list[float]] | None
    scale: dict[str, float] | None
    # Series with the same key share a world; None: a world of its own.
    key: tuple[str, ...] | None
    reference: str | None


def placement(
    volume: dicom.Volume, name: str, world_name: str, measurement: str | None, original: dict[str, str]
) -> Placement:
    """Positioned: the full affine into the patient frame. DICOM UIDs are not reliably unique
    (anonymisers reuse them), so a frame only splits a scope, never joins two: within a
    measurement event across files (its reference, a hash of the original frame UID), else
    within this file only. ``original`` maps de-identified UIDs back.
    Not positioned (a secondary capture): pixel spacing alone, a space of its own."""
    if not volume.positioned:
        steps = np.linalg.norm(volume.affine[:3, :3], axis=0)  # x, y, z
        return Placement(
            space=world_name or f"{name} (pixel scaled)",
            affine=None,
            scale=dict(zip(WORLD_AXES, [float(steps[2]), float(steps[1]), float(steps[0])])),
            key=None,
            reference=None,
        )
    frame = text(tag(volume, "FrameOfReferenceUID"))
    if not frame:
        key = None
    elif measurement:
        key = ("event", measurement, frame)
    else:
        key = ("file", text(tag(volume, "PatientID")), text(tag(volume, "StudyInstanceUID")), frame)
    return Placement(
        space=world_name or f"patient frame {frame[-12:] if frame else name} (mm, RAS)",
        affine=world_affine(volume.affine),
        scale=None,
        key=key,
        reference=f"mikro:event/{measurement}/frame/{uid_hash(original.get(frame, frame))}"
        if measurement and frame
        else None,
    )


def uid_hash(uid: str) -> str:
    """A UID as a reference may hold it: hashed, so no UID leaves the converter."""
    return hashlib.sha256(uid.encode()).hexdigest()[:24]


def record_measurements(
    mikro: Mikro, specimen: Entity, measurement: Event | None, series: Sequence[tuple[dicom.Volume, ArrayDataset]]
) -> dict[str, str]:
    """MEASURES the specimen, per dataset id its measurement event's id: the given one, else
    one new event per study in this file (a study UID splits, never joins)."""
    events: dict[str, str] = {}
    by_study: dict[str, str] = {}
    for volume, dataset in series:
        study = text(tag(volume, "StudyInstanceUID"))
        known = measurement.id if measurement else by_study.get(study)
        anchor = mikro.create_coordinate_anchor(anchor=CoordinateAnchorInput(axis_anchors=()), dataset=dataset.id)
        mention = mikro.create_instance_mention(
            verb=InstanceVerb.MEASURES,
            source=MentionSourceInput(anchor=anchor.id),
            entity=specimen.id,
            **({"measurement": known} if known else {}),
        )
        if mention.measurement is None:
            raise ValueError(f"{dataset.name}: the server recorded no measurement")
        by_study.setdefault(study, mention.measurement.id)
        events[dataset.id] = mention.measurement.id
    return events


def place(dataset: ArrayDataset, world: Any, plan: Placement) -> None:
    """`register` for a scale; an explicit AFFINE edge otherwise (register has no rotation)."""
    if plan.affine is None:
        world.register(dataset, validity=PlacementValidity.INFERRED, scale=plan.scale)
        return
    intrinsic = dataset.intrinsic_system
    if intrinsic is None:
        raise ValueError("The dataset has no intrinsic coordinate system to place")
    intrinsic.transform_to(
        world,
        kind="BY_DIMENSION",
        parts=[
            DimensionPartInput(
                kind=PartKind.AFFINE,
                input_axes=WORLD_AXES,
                output_axes=WORLD_AXES,
                affine=plan.affine,
            )
        ],
        # Read off the headers: a registration may correct it (MANUAL).
        validity=PlacementValidity.INFERRED,
        name=f"{dataset.name} -> {world.name}",
    )


# Until the client is regenerated with `bindSpecimenFrame`.
BIND_FRAME = """
mutation BindSpecimenFrame($input: BindSpecimenFrameInput!) {
  bindSpecimenFrame(input: $input) { id }
}
"""


def bind_frame(mikro: Mikro, specimen: Entity, world: Any, event: str) -> None:
    """The world is the specimen at this session; its first becomes its main frame."""
    mikro.rath.query(
        BIND_FRAME, {"input": {"entity": specimen.id, "frame": world.id, "event": event}}
    )


def modality(volume: dicom.Volume) -> str:
    return str(volume.header.get("Modality", "")).upper()


# ---------------------------------------------------------------------------
# Anchors
# ---------------------------------------------------------------------------


def origin_anchor(data: xr.DataArray, name: str) -> CoordinateAnchorInput:
    return CoordinateAnchorInput(
        axis_anchors=tuple(AxisAnchorInput(axis=str(d), value=0) for d in data.dims),
        label=LabelInput(label=name),
    )


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChannelSpec:
    index: int
    label: str
    color: tuple[int, int, int, int]
    histogram: ValueHistogramInput
    clim: tuple[float, float]
    #: The scanner's own window, where the file has one: how it is drawn in any scene.
    window: tuple[float, float] | None = None


def channel_label(volume: dicom.Volume, index: int) -> str:
    if volume.rgb:
        return ("Red", "Green", "Blue", "Alpha")[index] if index < 4 else f"Sample {index}"
    kind, echo = volume.channels[index]
    several = len({e for _, e in volume.channels}) > 1
    base = kind.capitalize() or ("Hounsfield units" if modality(volume) == "CT" else modality(volume) or "Value")
    return f"{base} · TE {echo:g} ms" if several and echo is not None else base


def display_window(volume: dicom.Volume) -> tuple[float, float] | None:
    """``WindowCenter``/``WindowWidth``, the scanner's own window, in rescaled values."""
    center, width = number(tag(volume, "WindowCenter")), number(tag(volume, "WindowWidth"))
    if center is None or width is None or width <= 0:
        return None
    return center - width / 2, center + width / 2


def channel_specs(volume: dicom.Volume, data: xr.DataArray, pyramid: Sequence[xr.DataArray]) -> list[ChannelSpec]:
    total = data.sizes["c"]
    # One window for several channels (magnitude and phase) would fit neither.
    window = display_window(volume) if total == 1 else None
    specs: list[ChannelSpec] = []
    for index in range(total):
        slice_ = data.isel(c=index)
        if slice_.nbytes > HISTOGRAM_BUDGET_BYTES and len(pyramid) > 1:
            slice_ = pyramid[-1].isel(c=index)
        histogram = ValueHistogramInput.from_array(slice_)
        if volume.rgb:
            clim = (0.0, 255.0)
        elif window is not None:
            clim = window
        else:
            clim = (
                histogram.p1 if histogram.p1 is not None else histogram.min,
                histogram.p99 if histogram.p99 is not None else histogram.max,
            )
        if volume.rgb:
            color = rgba(((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255))[index % 4])
        else:
            color = rgba((255, 255, 255)) if total == 1 else rgba(FALLBACK_COLORS[index % len(FALLBACK_COLORS)])
        specs.append(
            ChannelSpec(
                index=index,
                label=channel_label(volume, index),
                color=color,
                histogram=histogram,
                clim=(float(clim[0]), float(clim[1])),
                window=None if volume.rgb else window,
            )
        )
    return specs


def channel_anchors(volume: dicom.Volume, specs: Sequence[ChannelSpec]) -> list[CoordinateAnchorInput]:
    """Per channel its label, its histogram, what its values are of and the window the scanner gave it."""
    return [
        CoordinateAnchorInput(
            axis_anchors=(AxisAnchorInput(axis="c", value=spec.index),),
            value_histogram=spec.histogram,
            label=LabelInput(label=spec.label),
            meaning=meaning(volume, spec.index),
            default_display=DefaultDisplayInput(clim_min=spec.window[0], clim_max=spec.window[1])
            if spec.window
            else None,
        )
        for spec in specs
    ]


# ---------------------------------------------------------------------------
# The scene
# ---------------------------------------------------------------------------


def author_layers(
    mikro: Mikro,
    dataset: ArrayDataset,
    scene: Any,
    specs: Sequence[ChannelSpec],
    is_volume: bool,
    projection: ProjectionMode,
    rgb: bool,
) -> int:
    """One layer per channel; a packed RGB pixel is one layer over its three components."""
    if rgb:
        if is_volume:  # an RGB layer has no projection mode: a render graph says it
            mikro.create_layer(
                lens=dataset.lens().id,
                scene=scene.id,
                render_graph=composite_graph(
                    [
                        {
                            "lens": dataset.lens(c=index).id,
                            "color": rgba(primary),
                            "colormap": ColorMap.INTENSITY,
                            "clim_min": 0.0,
                            "clim_max": 255.0,
                            "mode": projection,
                        }
                        for index, primary in enumerate(RGB_PRIMARIES)
                    ]
                ),
                blending=Blending.ADDITIVE,
                visible=True,
                order=0,
            )
        else:
            mikro.create_rgb_layer(
                lens=dataset.lens().id,
                scene=scene.id,
                red_lens=dataset.lens(c=0).id,
                green_lens=dataset.lens(c=1).id,
                blue_lens=dataset.lens(c=2).id,
                clim_min=0.0,
                clim_max=255.0,
                visible=True,
                order=0,
            )
        return 1

    for spec in specs:
        common = dict(
            lens=dataset.lens(c=spec.index).id,
            scene=scene.id,
            colormap=ColorMap.INTENSITY,
            color=spec.color,
            clim_min=spec.clim[0],
            clim_max=spec.clim[1],
            blending=Blending.ADDITIVE,
            visible=True,
            order=spec.index,
        )
        if is_volume:
            mikro.create_volume_layer(mode=projection, **common)
        else:
            mikro.create_intensity_layer(**common)
    return len(specs)


def compose_scene(
    mikro: Mikro,
    name: str,
    system: Any,
    dataset: ArrayDataset,
    specs: Sequence[ChannelSpec],
    is_volume: bool,
    projection: ProjectionMode,
    rgb: bool,
) -> Scene:
    scene = mikro.create_scene(
        name=name,
        coordinate_system=system.id,
        blending=Blending.ADDITIVE,
        preferred_view=PreferredView.THREE_D if is_volume else PreferredView.TWO_D,
    )
    layers = author_layers(mikro, dataset, scene, specs, is_volume, projection, rgb)
    mikro.set_lens_default_scene(lens=dataset.lens().id, scene=scene.id)
    logger.info("Scene %s: %s layer(s)", scene.id, layers)
    return scene


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


def series_name(volume: dicom.Volume) -> str:
    header = volume.header
    title = text(header.get("SeriesDescription")) or text(header.get("ProtocolName")) or modality(volume) or "DICOM"
    series = header.get("SeriesNumber")
    return f"{title} #{series}" if series is not None else title


def dicom_paths(path: str, scratch: str) -> list[str]:
    """The file itself, or every file of the zip it is (extracted into ``scratch``)."""
    if not zipfile.is_zipfile(path):
        return [path]
    with zipfile.ZipFile(path) as archive:
        archive.extractall(scratch)
    return sorted(os.path.join(root, name) for root, _, names in os.walk(scratch) for name in names)


def read_volumes(paths: Sequence[str]) -> list[dicom.Volume]:
    """Every series that stacks into a grid; one that does not is logged and left out."""
    volumes = []
    for group in dicom.group_series(dicom.read_headers(paths)):
        try:
            volumes.append(dicom.build_volume(group))
        except Exception as exc:  # one unreadable series must not lose the study
            logger.warning("Skipping series %s: %s", group[0].get("SeriesDescription", "?"), exc)
    return volumes


@app.action(
    name="Convert DICOM to Datasets",
    description=(
        "Read a DICOM file, or a zip of a whole study, and upload one pyramided dataset "
        "per series, with its MR or CT scanner and how it recorded it, placed in the patient frame."
    ),
    collections=["conversion"],
    logo=logo_of("convert_dicom_to_datasets"),
)
def convert_dicom_to_datasets(
    file: Annotated[File, Requires(key=EXTENSION, operator=DescriptorOperator.IN, value=["dcm", "dicom", "ima", "zip"])],
    mikro: Mikro,
    task: Task,
    levels: int = 6,
    method: str = "mean",
    stage_scene: bool = True,
    projection: str = "mip",
    world_name: str = "",
    keep_identifying: bool = False,
    deidentify: bool = True,
    specimen: Entity | None = None,
    measurement: Event | None = None,
) -> list[ArrayDataset]:
    """Convert a DICOM file or a zipped study into one dataset per series.

    Args:
        file: A .dcm (one slice, or an enhanced multi-frame file) or a .zip of DICOM files.
        levels: Pyramid levels, full resolution included.
        method: Downsampling reduction (max, mean, sum, min, nearest).
        stage_scene: Compose a scene over each placement.
        projection: mip, attenuated_mip, volume or isosurface.
        world_name: Name of the space, overriding the frame of reference's.
        keep_identifying: Keep patient, physician and institution tags in the stored header.
        deidentify: Upload a de-identified copy of the files and convert that (the original
            file stays); the specimen's name becomes its patient name and ID.
        specimen: Who or what was scanned (a patient): each series MEASURES it.
        measurement: The session (a MEASUREMENT event) the series belong to; with a specimen and
            none, one new event per study. Series of one event share a world across files.
    """
    if measurement is not None and specimen is None:
        raise ValueError("A measurement needs the specimen it measured")
    if deidentify and keep_identifying:
        raise ValueError("Pick one: deidentify or keep_identifying")
    assert file.store, "No file provided"
    if method not in REDUCTIONS:
        raise ValueError(f"Unknown reduction {method!r}")
    if projection not in PROJECTIONS:
        raise ValueError(f"Unknown projection {projection!r}; pick one of {', '.join(PROJECTIONS)}")

    task.progress(0, "Downloading file")
    source, original = file, {}
    with file.as_path() as path, tempfile.TemporaryDirectory(prefix="dicom-converter-") as scratch:
        paths = dicom_paths(path, os.path.join(scratch, "in"))
        if deidentify:
            task.progress(3, "De-identifying")
            clean = deid.deidentify(paths, os.path.join(scratch, "clean"), specimen.name if specimen else "")
            for note in clean.skipped:
                logger.warning("Left out of the de-identified copy: %s", note)
            if not clean.paths:
                raise ValueError(f"{file.name}: no DICOM image survived de-identification")
            archive = os.path.join(scratch, "deidentified.zip")
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
                for clean_path in clean.paths:
                    out.write(clean_path, os.path.basename(clean_path))
            source = mikro.from_file_like(
                file=archive, file_name=f"{specimen.name if specimen else 'deidentified'} DICOM.zip"
            )
            original = {new: old for old, new in clean.uids.items()}
            paths = clean.paths
        task.progress(5, "Reading the series")
        volumes = read_volumes(paths)
    if not volumes:
        raise ValueError(f"{file.name} holds no DICOM image series that stacks into a volume")

    series: list[tuple[dicom.Volume, ArrayDataset, list, bool]] = []
    for position, (volume, identifier) in enumerate(zip(volumes, series_identifiers(volumes))):
        name = series_name(volume)
        start = 10 + 90 * position // len(volumes)
        task.progress(start, f"Uploading {name} {tuple(volume.data.shape)}")
        for note in volume.notes:
            logger.info("%s: %s", name, note)

        data = data_array(volume)
        is_volume = data.sizes["z"] > 1
        pyramid = build_pyramid(data, levels=levels, method=method)
        specs = channel_specs(volume, data, pyramid)
        how = recorded(volume, volumes)
        # The header is the file's to say: kept there, and the dataset carries no copy.
        mikro.set_file_metadata(
            file=source.id,
            series_identifier=identifier,
            format="dicom",
            metadata_string=header_json(volume, source, keep_identifying),
        )
        dataset = mikro.create_array_dataset(
            data=pyramid[0],
            scales=scales_from(pyramid, method),
            name=name,
            axes=axes_for(data, long_names=AXIS_LONG_NAMES),
            anchors=[
                origin_anchor(data, name),
                *channel_anchors(volume, specs),
            ],
            recorded_with=how.recorded_with,
            recording=how.recording,
            started_at=how.started_at,
            stated=how.stated,
            source_files=[
                SourceFileInput(
                    file=source.id,
                    series_identifier=identifier,
                    # A rescale (CT's Hounsfield offset) was applied: no longer the file's values.
                    value_relation=ValueRelation.TRANSFORMED if volume.rescaled else ValueRelation.IDENTICAL,
                )
            ],
        )

        series.append((volume, dataset, specs, is_volume))

    events: dict[str, str] = {}
    if specimen is not None:
        task.progress(95, f"Recording what {specimen.name} was measured in")
        events = record_measurements(mikro, specimen, measurement, [(v, d) for v, d, _, _ in series])

    worlds: dict[tuple[str, ...], Any] = {}
    for volume, dataset, specs, is_volume in series:
        plan = placement(volume, dataset.name, world_name, events.get(dataset.id), original)
        world = worlds.get(plan.key) if plan.key else None
        if world is None:
            world = space_3d(mikro, plan.space, unit="millimeter", axes=WORLD_AXES, reference=plan.reference)
            if plan.key:
                worlds[plan.key] = world
            event = events.get(dataset.id)
            if specimen is not None and event and plan.affine is not None:
                bind_frame(mikro, specimen, world, event)
        place(dataset, world, plan)
        if stage_scene:
            compose_scene(mikro, dataset.name, world, dataset, specs, is_volume, PROJECTIONS[projection], volume.rgb)

    task.progress(100, f"Converted {len(series)} series of {file.name}")
    return [dataset for _, dataset, _, _ in series]


if __name__ == "__main__":
    run(app)
