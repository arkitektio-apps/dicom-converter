"""Offline checks for what would go wrong silently: slices stacked in file order, a rescale
dropped, and a patient-frame affine landing transposed or unflipped in the world."""

import datetime
import json
from types import SimpleNamespace

import numpy as np
import pydicom
import reference
from pydicom.data import get_testdata_file
from pydicom.dataset import FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

import app as M
import dicom


def test_the_app_declares_its_action():
    declaration = M.app.registry.to_implement_agent_input().model_dump(mode="json", exclude_none=True)
    [implementation] = declaration["implementations"]
    assert implementation["interface"] == "convert_dicom_to_datasets"
    args = {arg["key"]: arg for arg in implementation["definition"]["args"]}
    assert args["file"]["identifier"] == "@mikro/file"
    assert "mikro" not in args and "task" not in args


def write_slice(path, series, depth, value):
    ds = pydicom.Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, ds.file_meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID, ds.Modality, ds.KVP = series, "CT", 120
    ds.Rows, ds.Columns = 2, 3
    ds.PixelSpacing = [0.5, 0.25]  # row spacing, column spacing
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    ds.ImagePositionPatient = [10.0, 20.0, depth]
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    ds.PixelData = np.full((2, 3), value, dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)


def test_slices_stack_by_position_are_rescaled_and_land_in_ras(tmp_path):
    series = generate_uid()
    # Written out of order: file order must not be slice order.
    for name, depth, value in (("a", 6.0, 1300), ("b", 0.0, 1000), ("c", 3.0, 1100)):
        write_slice(tmp_path / f"{name}.dcm", series, depth, value)

    [group] = dicom.group_series(dicom.read_headers(sorted(str(p) for p in tmp_path.iterdir())))
    volume = dicom.build_volume(group)

    assert volume.data.shape == (1, 1, 3, 2, 3)
    assert volume.data[0, 0, :, 0, 0].tolist() == [-24, 76, 276]  # Hounsfield units, by depth
    by = reference.Told(volume)
    assert reference.amounts(by.held("voltage"), "kV") == [120]
    assert [axis.becomes for axis in by.raw()] == [("y", "x"), ("y", "x")]
    assert M.meaning(volume, 0).unit == "HU"

    matrix = np.asarray(M.world_affine(volume.affine))  # (z, y, x) -> (S, A, R)
    got = matrix[:, :3] @ np.array([2.0, 1.0, 2.0]) + matrix[:, 3]
    # LPS (10 + 2 * 0.25, 20 + 1 * 0.5, 6) is RAS (-10.5, -20.5, 6).
    assert np.allclose(got, [6.0, -20.5, -10.5])


def test_text_in_a_header_stays_text(tmp_path):
    """A time of 083015 is not 83015, and a serial number of digits is no quantity."""
    write_slice(tmp_path / "a.dcm", generate_uid(), 0.0, 1000)
    ds = pydicom.dcmread(tmp_path / "a.dcm")
    ds.StudyTime, ds.DeviceSerialNumber, ds.SoftwareVersions, ds.KVP = "083015", "0012", "15", 120
    ds.save_as(tmp_path / "a.dcm")
    [volume], _ = reference.read([str(tmp_path / "a.dcm")])

    header = json.loads(M.header_json(volume, SimpleNamespace(name="a.dcm", id="1"), False))["header"]
    assert (header["StudyTime"], header["DeviceSerialNumber"], header["KVP"]) == ("083015", "0012", 120)
    assert header["SoftwareVersions"] == "15"
    scanner = next(p for p in reference.Told(volume).how.recorded_with.elements if p.kind == "CONSOLE")
    assert scanner.serial_number == "0012"


def test_each_volume_has_a_name_in_its_file_that_gives_no_uid_away():
    one, other = generate_uid(), generate_uid()
    volumes = []
    for uid in (one, other, one):
        header = pydicom.Dataset()
        header.SeriesInstanceUID = uid
        volumes.append(SimpleNamespace(header=header, sources=[]))
    names = M.series_identifiers(volumes)
    assert len(set(names)) == 3
    assert names[2] == f"{names[0]}:2"
    assert not any(one in name or other in name for name in names)
    assert M.series_identifiers(volumes) == names


def test_a_compressed_file_reads_like_the_plain_one():
    """Archives send JPEG 2000 and lossless JPEG; without a decoder the series was skipped."""
    plain, *compressed = (
        reference.read([get_testdata_file(name)])
        for name in ("MR_small.dcm", "MR_small_jp2klossless.dcm", "MR_small_jpeg_ls_lossless.dcm", "MR_small_RLE.dcm")
    )
    assert not plain[1]
    for volumes, lost in compressed:
        assert not lost
        assert np.array_equal(volumes[0].data, plain[0][0].data)


def frame(second=None, offset=None):
    """An image of ``build_volume``'s stacks: only its times count here."""
    midnight = datetime.datetime(2026, 1, 1, tzinfo=datetime.UTC)
    acquired = None if second is None else midnight + datetime.timedelta(seconds=second)
    return SimpleNamespace(acquired=acquired, offset=offset)


def test_a_clock_of_whole_seconds_does_not_order_slices():
    """GE writes whole seconds: slices a tenth apart would seem to begin in two heaps."""
    fine = [[frame(z * 0.4 + t * 2.0) for t in range(3)] for z in range(5)]
    _, starts, offsets = dicom.timing(fine)
    assert starts.tolist() == [0.0, 2.0, 4.0]
    assert np.allclose(offsets, [0, 0.4, 0.8, 1.2, 1.6])

    coarse = [[frame(int(z * 0.4) + t * 2) for t in range(3)] for z in range(5)]
    began, starts, offsets = dicom.timing(coarse)
    assert began is not None and starts is None and offsets is None

    far = [[frame(t * 60) for t in range(3)]]
    assert dicom.timing(far)[1].tolist() == [0, 60, 120]


def test_slice_times_that_differ_between_volumes_are_not_said():
    alike = [[frame(offset=z * 0.1) for _ in range(3)] for z in range(3)]
    assert np.allclose(dicom.timing(alike)[2], [0, 0.1, 0.2])
    alike[1][0].offset = 2.6  # Siemens' first volume
    assert np.allclose(dicom.timing(alike)[2], [0, 0.1, 0.2])
    alike[1][2].offset = 2.6
    assert dicom.timing(alike)[2] is None
