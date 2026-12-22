"""An MR header as a pulse train: what was done to the spins, in order.

Enhanced files say it outright (MR Pulse Sequence, MR Modifier). Classic ones say it in codes
(ScanningSequence, SequenceVariant, ScanOptions), of which only DICOM's own are read here.
A step that no tag states and that follows from one that does is marked ``inferred``. What
neither says is left out: an absent code is not a "no".
"""

from typing import Any

from mikro.api.schema import (
    MrDiffuseStepInput,
    MrExciteStepInput,
    MrNucleus,
    MrPreparation,
    MrPrepareStepInput,
    MrPulseTrainInput,
    MrReadStepInput,
    MrRefocusStepInput,
    MrSpoiling,
    MrSpoilStepInput,
    MrSteadyState,
    MrTrajectory,
)

import dicom
from hardware import receive_coil, transmit_coil
from quantity import qty

#: Enhanced files: the tag, and the preparation each of its values is.
PREPARATIONS: dict[str, dict[str, tuple[MrPreparation, ...]]] = {
    "T2Preparation": {"YES": (MrPreparation.T2_PREPARATION,)},
    "SaturationRecovery": {"YES": (MrPreparation.SATURATION_RECOVERY,)},
    "MagnetizationTransfer": {
        "ON_RESONANCE": (MrPreparation.MAGNETIZATION_TRANSFER,),
        "OFF_RESONANCE": (MrPreparation.MAGNETIZATION_TRANSFER,),
    },
    "SpatialPresaturation": {"SLAB": (MrPreparation.SPATIAL_SATURATION,)},
    "SpectrallySelectedSuppression": {
        "FAT": (MrPreparation.FAT_SUPPRESSION,),
        "WATER": (MrPreparation.WATER_SUPPRESSION,),
        "FAT_AND_WATER": (MrPreparation.FAT_SUPPRESSION, MrPreparation.WATER_SUPPRESSION),
    },
}
#: What such a tag's "NO" or "NONE" rules out.
RULED_OUT = {
    "InversionRecovery": (MrPreparation.INVERSION,),
    "T2Preparation": (MrPreparation.T2_PREPARATION,),
    "SaturationRecovery": (MrPreparation.SATURATION_RECOVERY,),
    "MagnetizationTransfer": (MrPreparation.MAGNETIZATION_TRANSFER,),
    "SpatialPresaturation": (MrPreparation.SPATIAL_SATURATION,),
    "SpectrallySelectedSuppression": (MrPreparation.FAT_SUPPRESSION, MrPreparation.WATER_SUPPRESSION),
}
#: Classic files: DICOM's codes in SequenceVariant and ScanOptions.
CODES = {
    "MTC": MrPreparation.MAGNETIZATION_TRANSFER,
    "FS": MrPreparation.FAT_SUPPRESSION,
}


def _said(volume: dicom.Volume, keyword: str) -> Any:
    return dicom.find(volume.header, keyword)


def _codes(volume: dicom.Volume, keyword: str) -> list[str]:
    value = _said(volume, keyword)
    if value is None:
        return []
    return [value] if isinstance(value, str) else [str(item) for item in value]


def nucleus(volume: dicom.Volume) -> MrNucleus | None:
    """``1H`` (classic) or ``1H``/``H1`` (enhanced) as mikro names it."""
    said = str(_said(volume, "ResonantNucleus") or _said(volume, "ImagedNucleus") or "").upper()
    letters = "".join(c for c in said if c.isalpha())
    digits = "".join(c for c in said if c.isdigit())
    return MrNucleus.__members__.get(f"{letters}{digits}")


def _preparations(volume: dicom.Volume) -> tuple[list[MrPrepareStepInput], list[MrPreparation]]:
    """The preparations stated, and those stated not to have been used."""
    steps: list[MrPrepareStepInput] = []
    time = dicom.number(_said(volume, "InversionTime")) or dicom.number(_said(volume, "InversionTimes"))
    stated = str(_said(volume, "InversionRecovery")) == "YES" or "IR" in _codes(volume, "ScanningSequence")
    if stated or time:
        steps.append(
            MrPrepareStepInput(
                preparation=MrPreparation.INVERSION,
                at=qty(-time, "ms") if time else None,
                component=transmit_coil(volume),
                inferred=not stated,  # an inversion time and no word of the inversion
            )
        )
    found: list[MrPreparation] = []
    for keyword, meanings in PREPARATIONS.items():
        found.extend(meanings.get(str(_said(volume, keyword)), ()))
    codes = _codes(volume, "SequenceVariant") + _codes(volume, "ScanOptions")
    found.extend(meant for code, meant in CODES.items() if code in codes)
    if "SP" in _codes(volume, "ScanOptions"):  # in SequenceVariant the same letters are "spoiled"
        found.append(MrPreparation.SPATIAL_SATURATION)
    steps.extend(MrPrepareStepInput(preparation=kind, component=transmit_coil(volume)) for kind in dict.fromkeys(found))

    used = {step.preparation for step in steps}
    without = [
        kind
        for keyword, kinds in RULED_OUT.items()
        if str(_said(volume, keyword)) in ("NO", "NONE")
        for kind in kinds
        if kind not in used
    ]
    return steps, without


def _partial_fourier(volume: dicom.Volume) -> bool | None:
    said = str(_said(volume, "PartialFourier"))
    if said in ("YES", "NO"):
        return said == "YES"
    options = _codes(volume, "ScanOptions")
    return True if "PFP" in options or "PFF" in options else None


def pulse_train(volume: dicom.Volume) -> MrPulseTrainInput:
    """The series' train. Its inversion, flip angle and echoes are the state's own."""
    prepare, without = _preparations(volume)
    families = _codes(volume, "ScanningSequence")
    echo_kind = str(_said(volume, "EchoPulseSequence"))
    spin_echo = "SE" in families or echo_kind in ("SPIN", "BOTH")
    planar = "EP" in families or str(_said(volume, "EchoPlanarPulseSequence")) == "YES"
    two_d = str(_said(volume, "MRAcquisitionType")) == "2D"
    varies = {"Y": True, "N": False}.get(str(_said(volume, "VariableFlipAngleFlag")))
    lines = dicom.number(_said(volume, "EchoTrainLength"))
    weighted = any(weighting is not None for weighting in volume.diffusion)
    # A derived map in the series has an echo time of 0.
    echoes = sorted({echo for _, echo in volume.channels if echo})

    steps: list[Any] = [
        *prepare,
        MrExciteStepInput(
            at="0 ms",
            component=transmit_coil(volume),
            flip_angle=qty(_said(volume, "FlipAngle"), "deg"),
            variable_flip_angle=varies,
            # A 3D file's slice thickness is a partition's, not the slab's.
            thickness=qty(_said(volume, "SliceThickness"), "mm") if two_d else None,
        ),
    ]
    if weighted:
        steps.append(MrDiffuseStepInput())
    if spin_echo:
        # Halfway to the echo, unless a train of echoes or diffusion gradients moves it.
        one_pulse = len(echoes) == 1 and not weighted and (planar or not lines or lines <= 1)
        steps.append(
            MrRefocusStepInput(
                at=qty(echoes[0] / 2, "ms") if one_pulse else None, component=transmit_coil(volume), inferred=True
            )
        )
    trajectory = str(_said(volume, "GeometryOfKSpaceTraversal"))
    for echo in echoes or [None]:
        steps.append(
            MrReadStepInput(
                at=qty(echo, "ms"),
                component=receive_coil(volume),
                trajectory=MrTrajectory.__members__.get(trajectory),
                pixel_bandwidth=qty(_said(volume, "PixelBandwidth"), "Hz"),
                echo_train_length=int(lines) if lines and lines >= 1 else None,
                partial_fourier=_partial_fourier(volume),
            )
        )
    spoiling = MrSpoiling.__members__.get(str(_said(volume, "Spoiling")))
    if spoiling or "SP" in _codes(volume, "SequenceVariant"):
        steps.append(MrSpoilStepInput(spoiling=spoiling))

    steady = MrSteadyState.__members__.get(str(_said(volume, "SteadyStatePulseSequence")))
    if steady is None and "TRSS" in _codes(volume, "SequenceVariant"):
        steady = MrSteadyState.TIME_REVERSED
    averages = dicom.number(_said(volume, "NumberOfAverages"))
    return MrPulseTrainInput(
        steps=tuple(steps),
        averages=averages if averages and averages > 0 else None,
        steady_state=steady,
        without=tuple(without),
    )
