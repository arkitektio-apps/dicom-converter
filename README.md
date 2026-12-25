# dicom-converter

Converts DICOM series (MR, CT, and anything else that stacks) into pyramided mikro datasets.

## The action

**Convert DICOM to Datasets** (`convert_dicom_to_datasets`) takes a mikro `File` that is a
single `.dcm` (one slice, or an enhanced multi-frame file) or a `.zip` of a whole study, plus
`levels`, `method`, `stage_scene`, `projection`, `world_name` and `keep_identifying`. It
returns one dataset per series.

## What it reads

- **Series**: grouped by `SeriesInstanceUID`, split again where a series mixes grids (a
  three-plane localizer). A series that is not a regular stack is skipped with a warning.
- **Axes**: `x` column, `y` row, `z` slice along the plane normal, sorted by position, not by
  file name. Echoes and value kinds (magnitude, phase) become `c`; repeats become `t`.
  Siemens mosaics, UIH volumes tiled into one image and enhanced multi-frame files are unpacked.
  JPEG, JPEG 2000 and RLE files are decoded.
- **Values**: the rescale slope and intercept are applied (CT is in Hounsfield units), and
  the source file is then linked as `TRANSFORMED`.
- **Placement**: an affine edge from the image position, orientation and slice step (a tilted
  gantry is the shear it is) into a millimetre RAS space. DICOM UIDs are not reliably unique,
  so the `FrameOfReferenceUID` only splits a scope, never joins two: series of one
  `measurement` event share a space across files; without one, only series of this file with
  the same patient, study and frame do. An image with no position gets pixel spacing alone.
  The edge is INFERRED (read off headers), so a registration may correct it. With a
  `specimen`, each session's space is bound to it as its frame at that event; its first is
  its main frame.
- **De-identification** (`deidentify`, on by default): converts a de-identified copy, uploaded
  as its own File and linked as the datasets' source. The original File is not deleted.
  - **Removed:** a conservative PS3.15 Basic Profile subset: patient, visit and results groups,
    every person name, institution, station, accession and request element, curves, overlays,
    and every private element but the few that place or weight images (`KEPT_PRIVATE` in
    `deid.py`). Where a kept vendor blob repeats a name or serial number, it is blanked.
  - **Kept:** sex, age, size and weight, and the dates.
  - **Replaced:** UIDs, consistently within one call. The specimen's name becomes the patient
    name and ID.
  - **Left out:** files that declare burned-in text, secondary captures, and DICOMDIRs.
  - Faces are not removed.
- **Knowledge graph**: give a `specimen` (the patient) and every series MEASURES it, in the
  given `measurement` event or one new event per study of the file.
- **Hardware** (`hardware.py`): one scanner per study in typed parts (MR: system, magnet, gradients,
  table, every coil its series used; CT: system, tube, gantry, table, detector), stored once by its
  content. What each part was set to is in the recording.
- **Recording** (`dicom_recording.py`): how the scanner made the series, as blocks in each other.
  The image was calculated, so it is a RECONSTRUCTION, around the blocks that read the raw data:

  | | from the outside in |
  |---|---|
  | MR 2D | volumes, averages, repetitions (one per TR), slices, then one repetition |
  | MR 3D | volumes, averages, repetitions, then one repetition; the slices are a raw axis, `kz` |
  | CT | volumes, slices, one read of all projections; a spiral has no slices of its own |

  - **One repetition** is preparations (inversion at -TI, fat suppression, ...), the excitation all
    times count from, diffusion or flow gradients, one read per echo at its TE, spoiling.
  - **Raw axes** say what they became, how many lines were read, the acceleration, and whether
    phase encoding ran backwards (Siemens and newer GE files).
  - **Slice times** and multiband (Siemens, UIH), and when each volume began.
  - **Per volume or slice**: b-values and directions (scanner RAS) are lists over `t`; a tube
    current that follows the body is one over `z`.
  - What no tag states is left out: a spin echo's refocusing pulse, the order lines were read in.
- **What the settings came to** (`stated`): a header has results more often than settings. They
  stand where they hold: flip angle, slice thickness and multiband on the excitation, b-values and
  velocity encoding on their gradients, the bandwidth on the read. Of the whole recording are what
  the scanner calls the sequence, its family and options, trajectory, SAR, B1 rms, dB/dt; the CT's
  pitch, collimation, dose index, dose-length product, tube charge.
- **A contrast agent** is a fact about the patient, not the scanner: it is only in the header.
- **What values are** (each channel's anchor): magnitude, phase, real, imaginary, a field map, or
  attenuation in Hounsfield units.
- **Header**: the first file's standard tags, kept with the file (`setFileMetadata`), one record per
  series under a hash of its UID. Patient, physician and
  institution tags, private tags and nested sequences are left out; `keep_identifying` keeps
  the named ones.

## What it does not

- GE's slice times, and in older files its phase-encoding polarity, are worked out from private
  protocol data: left out here. The same goes for the readout time of echo-planar scans. Convert
  with dcm2niix and use the NIfTI converter with its sidecar when those matter.
- The raw data (k-space, projections) is not in a DICOM file: the recording only says what it was.
- How much of k-space a partial Fourier scan read is not said, only that it was one.
- When a series began is only said where the file names its time zone; the header is kept either way.
- GE and classic Canon diffusion directions are left out (b-values are kept): GE's are not in the
  patient frame, and which frame Canon's are in is not settled.
- GE's delay between volumes is private: the repetition time is the tag's, without it.
- Philips' acceleration factor is private and left out.
- Philips values use the standard rescale (display values), not Philips' private scaling.
- Irregular slice spacing is noted and placed at the mean step, not resampled.

## Checked against

dcm2niix's reading of the public `neurolabusc/dcm_qa*` scans: GE, Siemens (mosaic, classic, XA
enhanced), Philips, Canon, UIH, and CT with gantry tilt. Position, field strength, frequency, TR,
TE, TI, flip angle, acceleration, phase encoding and its polarity, slice times, multiband, b-values
and directions, and the CT exposure.

- `uv run pytest` checks one or more series per vendor, as sent and de-identified. The fixtures
  hold the real headers with blank pixels (`tests/data`; the scans are BSD 2-Clause, (c) Chris
  Rorden, `tests/make_fixtures.py` packs them).
- `DCM_QA=/path/to/checkouts uv run pytest tests/test_reference.py` checks all 162 reference
  images, voxels included.
- Where the two differ on purpose, `KNOWN` in `tests/test_reference.py` says why.
