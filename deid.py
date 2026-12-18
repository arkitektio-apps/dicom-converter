"""De-identifies DICOM files before they enter the platform.

A conservative subset of the PS3.15 Basic Profile. Removed: anything that names a person,
a place or a request. Kept: what the conversion reads (geometry, sequence, the vendor
diffusion and mosaic elements). Dates stay, because longitudinal studies need them. UIDs
are remapped consistently within one call. Pixels are not changed: files that declare
burned-in text, and secondary captures, are left out. Faces are not removed.
"""

import hashlib
import hmac
import secrets
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pydicom
from pydicom._uid_dict import UID_dictionary
from pydicom.dataset import Dataset
from pydicom.errors import InvalidDicomError
from pydicom.multival import MultiValue

#: Private groups with vendor elements the reader needs: Siemens diffusion and CSA (mosaics), GE.
KEPT_PRIVATE_GROUPS = frozenset({0x0019, 0x0029, 0x0043})
#: Whole groups about the patient, the visit or the results.
REMOVED_GROUPS = frozenset({0x0010, 0x0032, 0x0038, 0x4008})
#: Patient elements the analysis needs that identify no one.
KEPT_PATIENT = frozenset({"PatientSex", "PatientAge", "PatientSize", "PatientWeight"})
REMOVED = frozenset(
    {
        "AccessionNumber", "InstitutionName", "InstitutionAddress", "InstitutionalDepartmentName",
        "InstitutionCodeSequence", "ReferringPhysicianAddress", "ReferringPhysicianTelephoneNumbers",
        "ReferringPhysicianIdentificationSequence", "PhysiciansOfRecordIdentificationSequence",
        "PerformingPhysicianIdentificationSequence", "OperatorIdentificationSequence",
        "PhysiciansReadingStudyIdentificationSequence", "StationName", "StudyID",
        "DeviceSerialNumber", "RequestingService", "RequestedProcedureID",
        "ScheduledProcedureStepID", "PerformedProcedureStepID", "PerformedStationName",
        "PerformedLocation", "PerformedStationAETitle", "ScheduledStationAETitle",
        "SourceApplicationEntityTitle", "ImageComments", "RequestAttributesSequence",
        "ReferencedPatientSequence", "AdmittingDiagnosesDescription",
        "AdmittingDiagnosesCodeSequence", "FillerOrderNumberImagingServiceRequest",
        "PlacerOrderNumberImagingServiceRequest", "ContentCreatorName", "OriginalAttributesSequence",
    }
)  # fmt: skip
SECONDARY_CAPTURE = "1.2.840.10008.5.1.4.1.1.7"
METHOD = (
    "dicom-converter: PS3.15 Basic Profile subset; dates retained; UIDs remapped; "
    "private groups 0019/0029/0043 retained; pixels unchanged"
)


@dataclass
class Deidentified:
    paths: list[str] = field(default_factory=list)
    #: Files left out, and why.
    skipped: list[str] = field(default_factory=list)
    #: Original UID -> its replacement.
    uids: dict[str, str] = field(default_factory=dict)


class _Remap:
    def __init__(self, uids: dict[str, str]) -> None:
        self.key = secrets.token_bytes(32)
        self.uids = uids

    def __call__(self, uid: str) -> str:
        if not uid or uid in UID_dictionary:  # a registered UID (a SOP class, a syntax) names no one
            return uid
        if uid not in self.uids:
            digest = hmac.new(self.key, uid.encode(), hashlib.sha256).digest()
            self.uids[uid] = f"2.25.{int.from_bytes(digest[:16], 'big')}"
        return self.uids[uid]


def scrub(ds: Dataset, remap: _Remap) -> None:
    """Removes identifying elements and remaps UIDs in place, sequences included."""
    for element in list(ds):
        tag = element.tag
        if tag.is_private:
            if tag.group not in KEPT_PRIVATE_GROUPS or element.VR == "PN":
                del ds[tag]
            continue
        if (
            (tag.group in REMOVED_GROUPS and element.keyword not in KEPT_PATIENT)
            or tag.group >> 8 in (0x50, 0x60)  # curves, overlays: may carry text
            or element.VR == "PN"
            or element.keyword in REMOVED
        ):
            del ds[tag]
        elif element.VR == "UI" and element.value:
            values = element.value
            element.value = (
                [remap(str(v)) for v in values] if isinstance(values, MultiValue) else remap(str(values))
            )
        elif element.VR == "SQ":
            for item in element.value:
                scrub(item, remap)


def refusal(ds: Dataset) -> str | None:
    """Why a file cannot be cleaned without touching its pixels."""
    if str(ds.get("BurnedInAnnotation", "")).upper() == "YES":
        return "declares burned-in text"
    if str(ds.get("SOPClassUID", "")).startswith(SECONDARY_CAPTURE):
        return "is a secondary capture (a screenshot may show names)"
    return None


def deidentify(paths: Sequence[str], out: str, patient: str = "") -> Deidentified:
    """Writes a de-identified copy of every DICOM file in ``paths`` into ``out``, under neutral
    names. ``patient`` (a pseudonym) becomes its PatientName and PatientID. Anything that is not
    DICOM (a DICOMDIR, which lists patients, too) is left out."""
    result = Deidentified()
    remap = _Remap(result.uids)
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            ds = pydicom.dcmread(path)
        except (InvalidDicomError, OSError, ValueError, AttributeError):
            result.skipped.append(f"{Path(path).name}: not DICOM")
            continue
        if "Rows" not in ds:
            result.skipped.append(f"{Path(path).name}: no image")
            continue
        if reason := refusal(ds):
            result.skipped.append(f"{ds.get('SeriesDescription', '?')}: {reason}")
            continue
        scrub(ds, remap)
        if getattr(ds, "file_meta", None) is not None:
            scrub(ds.file_meta, remap)
        ds.PatientName = patient
        ds.PatientID = patient
        ds.PatientIdentityRemoved = "YES"
        ds.DeidentificationMethod = METHOD
        target = folder / f"{len(result.paths):06d}.dcm"
        ds.save_as(target, enforce_file_format=True)
        result.paths.append(str(target))
    return result
