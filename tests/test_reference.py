"""The metadata of real scans from every vendor, against dcm2niix's reading of the same files.

The fixtures hold real headers and blank pixels (make_fixtures.py), and run everywhere. With
``DCM_QA=/path`` naming a folder of the neurolabusc/dcm_qa* checkouts, every series of theirs
is checked too, voxels included (about a minute):

    DCM_QA=~/dcm_qa uv run pytest tests/test_reference.py
"""

import json
import os
import re
import tarfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
import reference as R

import deid
import dicom

DATA = Path(__file__).resolve().parent / "data"
REFERENCES = json.loads((DATA / "references.json").read_text())

#: Where dcm2niix says something else, and why that is left so. A new line here needs a reason.
KNOWN = {
    # GE's delay between volumes is private: the tag's TR is the sequence's, dcm2niix adds the delay.
    "epiRT_IntAsc_GD33_3": "repetition_time",
    "epiRT_IntAsc_GD3s_2": "repetition_time",
    "epiRT_IntAsc_GD55_4": "repetition_time",
    "epiRT_IntDesHB3_GD33_6": "repetition_time",
    "epiRT_IntDesHB3_GD55_7": "repetition_time",
    "fMRI_Multiphase_Des_0.35Delay_3": "repetition_time",
    # Philips keeps the SENSE factor in a private sequence that is not read: left unsaid.
    "DT_HIGH_32DIR_SENSE_1201": "acceleration",
    "WIP_dti_ax_601": "acceleration",
    # Unevenly spaced slices: placed at the mean step, with a note in the metadata.
    "_2": "no volume lies",
    "unequal_classic_0_14": "no volume lies",
    "unequal_classic_descending_0_15": "no volume lies",
    # Three slices of a made-up file that all have the time 0: taken for a time nobody wrote down.
    "csa_vector_complete_1": "multiband",
    # The same, and a CSA header cut short: its b-value cannot be read.
    "csa_vector_truncated_2": ("multiband", "diffusion volume 0"),
}
#: What a vendor keeps to itself, and so is left unsaid. Not one of these may be said wrong.
UNSAID = {
    "GE": ("slice times: none", "phase encoding: reversed None"),
    # Old mosaics have no slice times at all: dcm2niix works them out of the protocol.
    "Siemens": ("slice times: none",),
}


def unexplained(reference: dict, volumes: list[dicom.Volume]) -> list[str]:
    known = KNOWN.get(reference["name"])
    expected = (*((known,) if isinstance(known, str) else known or ()), *UNSAID.get(reference["sidecar"].get("Manufacturer"), ()))
    return [f"{reference['name']}: {said}" for said in R.problems(reference, volumes) if not said.startswith(expected or "\0")]


@pytest.fixture(scope="module", params=sorted(REFERENCES))
def scans(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, list[str]]:
    folder = tmp_path_factory.mktemp(request.param)
    with tarfile.open(DATA / f"{request.param}.tar.xz") as archive:
        archive.extractall(folder, filter="data")
    return request.param, sorted(str(path) for path in folder.iterdir())


def check(name: str, paths: list[str]) -> None:
    volumes, lost = R.read(paths)
    assert not lost
    assert REFERENCES[name]
    assert [line for reference in REFERENCES[name] for line in unexplained(reference, volumes)] == []


def test_the_metadata_is_what_dcm2niix_reads(scans: tuple[str, list[str]]) -> None:
    check(*scans)


def test_a_deidentified_copy_keeps_the_metadata_and_nothing_that_names(
    scans: tuple[str, list[str]], tmp_path: Path
) -> None:
    """The default path: what is converted is the de-identified copy."""
    name, paths = scans
    clean = deid.deidentify(paths, str(tmp_path), "subject-1")
    assert len(clean.paths) == len(paths), clean.skipped
    check(name, clean.paths)

    for before, after in list(zip(paths, clean.paths))[:: max(1, len(paths) // 40)]:
        original = pydicom.dcmread(before, stop_before_pixels=True)
        # Not the new UIDs: five digits of a serial number turn up in random ones.
        written = re.sub(rb"2\.25\.\d+", b"", Path(after).read_bytes())
        for keyword in ("PatientName", "PatientID", "DeviceSerialNumber", "StationName", "StudyID", "InstitutionName",
                        "ReferringPhysicianName", "OperatorsName", "FrameOfReferenceUID", "StudyInstanceUID"):  # fmt: skip
            value = str(original.get(keyword) or "").strip()
            # A scanner may be named after its model, and a test patient after the format.
            if len(value) > 4 and value not in str(original.get("ManufacturerModelName")) and value != "dicom":
                assert value.encode() not in written, f"{keyword} {value!r} survives"


@pytest.mark.parametrize("name, slices", [("siemens-mosaic-dti", None), ("uih-tiles-dti", 20)])
def test_a_mosaic_is_cut_into_its_slices(name: str, slices: int | None, tmp_path: Path) -> None:
    """The fixture's tiles hold their own number: every slice must be one whole tile, in order."""
    with tarfile.open(DATA / f"{name}.tar.xz") as archive:
        archive.extractall(tmp_path, filter="data")
    volumes, _ = R.read(sorted(str(path) for path in tmp_path.iterdir()))
    for volume in volumes:
        count = volume.data.shape[2]
        assert slices is None or count == slices
        expected = np.arange(count)[None, None, :, None, None]
        assert (volume.data == expected).all() or (volume.data == expected[:, :, ::-1]).all()


CHECKOUTS = Path(os.environ["DCM_QA"]).expanduser() if os.environ.get("DCM_QA") else None


@pytest.mark.skipif(CHECKOUTS is None, reason="DCM_QA names no folder of dcm_qa checkouts")
@pytest.mark.parametrize("checkout", sorted(p.name for p in CHECKOUTS.iterdir()) if CHECKOUTS else ["-"])
def test_every_series_of_the_checkouts(checkout: str) -> None:
    assert CHECKOUTS is not None
    volumes, lost = R.read(sorted(str(p) for p in (CHECKOUTS / checkout / "In").rglob("*") if p.is_file()))
    assert not lost
    references = [r for p in sorted((CHECKOUTS / checkout / "Ref").rglob("*.json")) if (r := R.load_reference(p))]
    assert references
    said = [line for reference in references for line in unexplained(reference, volumes)]
    said += [
        f"{r['name']}: {differs}"
        for r in references
        if KNOWN.get(r["name"]) != "no volume lies" and (differs := R.voxels_differ(r, volumes))
    ]
    assert said == []


def test_a_study_is_one_scanner_and_each_series_says_its_coils(tmp_path: Path) -> None:
    """Swapping the coil must not make another scanner, and every step's coil must be a part of it."""
    with tarfile.open(DATA / "siemens-echoes.tar.xz") as archive:
        archive.extractall(tmp_path, filter="data")
    volumes, _ = R.read(sorted(str(path) for path in tmp_path.iterdir()))
    for index, volume in enumerate(volumes):
        volume.header.ReceiveCoilName, volume.header.TransmitCoilName = f"Head {index}", "Body"
    told = [R.Told(volume, volumes) for volume in volumes]
    scanners = [by.how.recorded_with for by in told]
    assert len(told) > 1
    assert all(scanner == scanners[0] for scanner in scanners)
    parts = {part.id for part in scanners[0].mr.hardware.components}
    for index, by in enumerate(told):
        [excitation] = by.holds("EXCITATION")
        assert [one.part for one in excitation.settings] == ["coil-body"]
        assert {read.part for read in by.reads()} == {f"coil-head-{index}"}
        named = {one.part for block in by.blocks for one in getattr(block, "settings", None) or ()}
        assert parts >= named
