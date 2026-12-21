"""Packs the fixtures of test_reference.py from checkouts of neurolabusc/dcm_qa*:

    python tests/make_fixtures.py /path/holding/the/dcm_qa/checkouts

Headers are kept as the scanner wrote them, private elements included. Pixels are blanked, so a
series is a few kilobytes: every tile of a mosaic holds its own number, everything else is 0.
"""

import io
import json
import sys
import tarfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import numpy as np
import pydicom
import reference
from pydicom.uid import ExplicitVRLittleEndian

import dicom

#: Fixture -> the checkout and the reference images (dcm2niix's names) it holds the series of.
FIXTURES = {
    "siemens-mosaic-dti": ("dcm_qa_stc", ["Siemens_ep2d_DTI_20_dir_AP_2"]),
    "siemens-csa-only": ("dcm_qa", ["csa_vector_complete_1"]),
    "siemens-echoes": ("dcm_qa_me", ["*"]),
    "siemens-philips-canon-enhanced": ("dcm_qa_enh", ["*"]),
    "ge-dti": ("dcm_qa_ge", ["Ax_DWI_TENSOR_R3_2"]),
    "philips-dti": ("dcm_qa_philips", ["WIP_dti_ax_601"]),
    "canon-dti": ("dcm_qa_canon", ["DTI_PA-AX_20d_12000"]),
    "uih-tiles-dti": ("dcm_qa_uih", ["dti_tra_dir16_AP_9_134431", "dti_tra_dir16_PA_rot_12_132222"]),
    "ct": ("dcm_qa_ct", ["*"]),
}


def blanked(path: str) -> bytes:
    ds = pydicom.dcmread(path)
    ds.filename = path
    frames = int(ds.get("NumberOfFrames", 1))
    pixels = np.zeros((frames, ds.Rows, ds.Columns * int(ds.get("SamplesPerPixel", 1))), dtype=f"u{ds.BitsAllocated // 8}")
    tiles = dicom.frames_of(ds)[0].tiles
    if tiles:
        rows, columns = ds.Rows // tiles[0], ds.Columns // tiles[1]
        for k in range(tiles[0] * tiles[1]):
            r, c = divmod(k, tiles[1])
            pixels[0, r * rows : (r + 1) * rows, c * columns : (c + 1) * columns] = k
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.PixelData = pixels.tobytes()
    ds["PixelData"].VR = "OW" if ds.BitsAllocated > 8 else "OB"
    out = io.BytesIO()
    ds.save_as(out, enforce_file_format=True, implicit_vr=False, little_endian=True)
    return out.getvalue()


def main(root: Path) -> None:
    warnings.filterwarnings("ignore")
    references = {}
    for name, (checkout, wanted) in FIXTURES.items():
        found = [
            r
            for path in sorted((root / checkout / "Ref").rglob("*.json"))
            if (wanted == ["*"] or path.stem in wanted) and (r := reference.load_reference(path))
        ]
        numbers = {int(r["sidecar"]["SeriesNumber"]) for r in found}
        paths = sorted(str(p) for p in (root / checkout / "In").rglob("*") if p.is_file())
        volumes_of = [g for g in dicom.group_series(dicom.read_headers(paths)) if int(g[0].get("SeriesNumber") or 0) in numbers]
        kept, placed = [], []
        for group in volumes_of:
            # A series number is reused between studies: keep the group a reference is an image of.
            volume = dicom.build_volume(group)
            there = [r for r in found if reference.lies_in(r, volume)]
            if there:
                kept.extend(header.filename for header in group)
                placed.extend(r["name"] for r in there)
        found = [r for r in found if r["name"] in placed]
        with tarfile.open(HERE / "data" / f"{name}.tar.xz", "w:xz", preset=9) as archive:
            for index, path in enumerate(kept):
                info = tarfile.TarInfo(f"{index:05d}.dcm")
                data = blanked(path)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        references[name] = [{k: v for k, v in r.items() if k != "image"} for r in found]
        print(name, len(kept), "files", len(found), "references", (HERE / "data" / f"{name}.tar.xz").stat().st_size // 1024, "kB")
    (HERE / "data" / "references.json").write_text(json.dumps(references, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
