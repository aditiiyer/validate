"""A Segment output: one cohort's structures for a dosimetric model, set up by the Segment window
(gui/segment.py) and read by a stage's run.

A Segment output is a Segment window's output folder:

    analysis/
        analysis.yaml          the Segment settings (gui: segmentation)
        segmentation.yaml      the manifest (writeManifest), written when a segmentation run ends
        task_logs/             the runs' task logs and error logs
    results/<run id>/segmentations/<patient ID>/
                               AI model outputs and the derived structures, saved under the
                               model's structure names (<patient>_<structure>_autoseg.dcm or .nii.gz)

Each structure the model needs is either "existing" (left in the patient's data, under its name
there; never copied) or "derive" (made from AI model outputs or with a built-in recipe, and saved).

Manifest (analysis/segmentation.yaml):

    data_dir: /data/cohort
    start_from: dicom
    model: Xerostomia (grade 2+)
    run_id: 20261217_101500        # the last segmentation run (a resumed run continues earlier ones)
    status: finished               # that run's status
    total_patients: 20             # patient folders in data_dir
    structures:
      Oral cavity: {source: existing, name: OralCav}
      Contralateral SCRR: {source: derive, method: built-in}
      Submandibular glands: {source: derive, method: CT_HN_SMIT}
    patients:                      # each patient recorded along the run's chain
      pt1:
        status: OK
        files: {Contralateral SCRR: results/<run id>/segmentations/pt1/pt1_Contralateral SCRR_autoseg.dcm}

File paths are relative to the Segment output folder.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import yaml

from validate import logs
from validate.data_io.read_inputs import discoverPatients, inferFileFormat
from validate.seg import structures

TASK = "segmentation"             # the segmentation run's task (validate.run.segmentCohort)
ANALYSIS_DIR = "analysis"
MANIFEST_NAME = "segmentation.yaml"
BUILT_IN = "built-in"             # method label of recipes that need no AI model of their own


def methodLabel(structName):
    """Auto-segmentation method: AI model's name or BUILT_IN or None if no recipe is registered.

    Args:
        structName (str): the structure, as named in the model.

    Returns:
        str: the label, or None.
    """
    derivation = structures.getDerivation(structName)
    if derivation is None:
        return None
    if derivation.type == "classic" or not derivation.aiModelName:
        return BUILT_IN
    return derivation.aiModelName


def checkDataDir(dataDir):
    """ Given a data folder (one subfolder per patient), list patient IDs, data types, and issues.
    Data type may be "dicom", "nifti" or "nrrd", from the first patient folder with readable data.

    Args:
        dataDir (str): the data folder.

    Returns:
        tuple: (list of patient IDs, start_from or None, list of errors found).
    """
    if not dataDir:
        return [], None, ["Select the data folder."]
    if not os.path.isdir(dataDir):
        return [], None, [f"Not a folder: {dataDir}"]
    patients = discoverPatients(dataDir)
    if not patients:
        return [], None, ["No patient folders (one subfolder per patient) in the data folder."]
    ids = [patientId for patientId, _ in patients]
    for _, patientDir in patients:
        try:
            fileFormat = inferFileFormat(patientDir)
        except (ValueError, OSError):
            continue
        if fileFormat == "dicom":
            return ids, "dicom", []
        nrrd = any(name.lower().endswith(".nrrd") for name in os.listdir(patientDir))
        return ids, "nrrd" if nrrd else "nifti", []
    return ids, None, ["No DICOM, NIfTI or NRRD files in the patient folders."]


def checkOutputDir(outDir, dataDir):
    """Check that an output folder is specified that it is outside the data folder
    (would otherwise be misidentified as a patient folder).

    Args:
        outDir (str): the output folder.
        dataDir (str): the data folder; if empty, only outDir being given is checked.

    Returns:
        list[str]: the errors found.
    """
    if not outDir:
        return ["Select the output folder."]
    if dataDir:
        out, data = os.path.realpath(outDir), os.path.realpath(dataDir)
        if out == data or out.startswith(data + os.sep):
            return ["Choose an output folder outside the data folder."]
    return []


def findStructureNames(dataDir):
    """Dictionary mapping patient IDs and structure names (sorted) from the DICOM RTSTRUCTs in the patient's sub-folder.
    Only file headers are read (pydicom). Formats other than DICOM, and NIfTI/NRRD return an empty list.

    Args:
        dataDir (str): the data folder.

    Returns:
        dict: {patient ID: list of names}, empty lists included.
    """
    import pydicom
    from pydicom.errors import InvalidDicomError

    found = {}
    for patientId, patientDir in discoverPatients(dataDir):
        names = set()
        for root, _, files in os.walk(patientDir):
            for fileName in files:
                try:
                    ds = pydicom.dcmread(os.path.join(root, fileName), stop_before_pixels=True,
                                         specific_tags=["Modality", "StructureSetROISequence"])
                except (InvalidDicomError, OSError, ValueError, AttributeError, TypeError):
                    continue
                if getattr(ds, "Modality", None) == "RTSTRUCT":
                    names.update(str(roi.ROIName).strip() for roi in getattr(ds, "StructureSetROISequence", [])
                                 if getattr(roi, "ROIName", None))
        found[patientId] = sorted(names)
    return found


# ----------------------------------------------------------------
# manifest
# ----------------------------------------------------------------

def manifestPath(outDir):
    """Path to segmentation manifest (may not exist yet).

    Args:
        outDir (str): the Segment output folder.

    Returns:
        Path: <outDir>/analysis/segmentation.yaml.
    """
    return Path(outDir) / ANALYSIS_DIR / MANIFEST_NAME


def writeManifest(outDir):
    """Write outDir's manifest from its last segmentation run (and resumed runs).

    Args:
        outDir (str): the Segment output folder.

    Returns:
        str: the manifest's path, or None if outDir has no segmentation run.
    """
    analysisDir = Path(outDir) / ANALYSIS_DIR
    last = logs.lastRun(analysisDir, TASK)
    if last is None:
        return None
    path, lastLog = last
    patients = {}
    for _, log in logs.runChain(analysisDir, path):
        patients.update(log.get("patients") or {})
    settings = lastLog.get("settings") or {}
    inputs = settings.get("input") or {}
    dataDir = inputs.get("data_dir")
    manifest = {
        "data_dir": dataDir,
        "start_from": inputs.get("start_from"),
        "model": (settings.get("model") or {}).get("name"),
        "run_id": lastLog["run_id"],
        "status": lastLog["status"],
        "total_patients": len(discoverPatients(dataDir)) if dataDir and os.path.isdir(dataDir) else None,
        "structures": {name: _manifestRecipe(name, recipe) for name, recipe in (settings.get("structures") or {}).items()},
        "patients": {patientId: {"status": entry.get("status"), "files": dict(entry.get("derived_files") or {})}
                     for patientId, entry in sorted(patients.items())},
    }
    target = manifestPath(outDir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = target.with_suffix(".tmp")
    with open(tmpPath, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)
    os.replace(tmpPath, target)
    return str(target)


def _manifestRecipe(structName, recipe):
    """A structure's entry in the manifest.

    Args:
        structName (str): the structure, as named in the model.
        recipe (dict or None): its entry in the settings.

    Returns:
        dict: {"source": "existing", "name"} or {"source": "derive", "method"}.
    """
    recipe = recipe or {}
    if recipe.get("source") == "existing":
        return {"source": "existing", "name": recipe.get("name") or structName}
    return {"source": "derive", "method": methodLabel(structName)}


def readManifest(outDir):
    """Read the manifest in the output folder if any (None otherwise).

    Args:
        outDir (str): the Segment output folder.

    Returns:
        dict: the manifest's contents, or None.
    """
    path = manifestPath(outDir)
    if not path.is_file():
        return None
    with open(path) as f:
        return yaml.safe_load(f)


def summary(manifest):
    """Summary listing patient sub-folders, patients recorded, those that succeeded, and those with errors.

    Args:
        manifest (dict or None): the manifest's contents.

    Returns:
        SimpleNamespace: the counts, as above.
    """
    patients = (manifest or {}).get("patients") or {}
    errors = sum(1 for entry in patients.values() if entry.get("status") == logs.STATUS_ERROR)
    total = (manifest or {}).get("total_patients")
    return SimpleNamespace(total=total if total is not None else len(patients), done=len(patients),
                           ready=len(patients) - errors, errors=errors)


def stageStructures(manifest):
    """The structures section of a stage's settings that use this Segment output: "existing" ones by
    their name in the data, saved ones as "segmented".

    Args:
        manifest (dict or None): the manifest's contents.

    Returns:
        dict: {structure: settings entry}.
    """
    stage = {}
    for name, recipe in ((manifest or {}).get("structures") or {}).items():
        if recipe.get("source") == "existing":
            stage[name] = {"source": "existing", "name": recipe.get("name") or name}
        else:
            stage[name] = {"source": "segmented"}
    return stage


def savedStructureFiles(outDir, patientId, structNames):
    """Paths to auto-segmented structures in the patient's output directory.

    Args:
        outDir (str): the Segment output folder.
        patientId (str): patient ID.
        structNames (list[str]): the structures to find.

    Returns:
        dict: {structure: path}, for every structure in structNames.

    Raises:
        ValueError: outDir has no manifest, or the patient wasn't segmented, failed, or lacks one of
            the structures.
    """
    manifest = readManifest(outDir)
    if manifest is None:
        raise ValueError(f"Not a Segment output (no {ANALYSIS_DIR}/{MANIFEST_NAME}): {outDir}")
    entry = (manifest.get("patients") or {}).get(patientId)
    if entry is None:
        raise ValueError(f"Required structures missing from segmentations_dir {outDir} for this patient: "
                         f"{', '.join(structNames)}.")
    if entry.get("status") == logs.STATUS_ERROR:
        raise ValueError(f"Segmentation failed for this patient in {outDir}; see its error log.")
    files = entry.get("files") or {}
    missing = [name for name in structNames if not files.get(name)]
    if missing:
        raise ValueError(f"Required structures missing from segmentations_dir {outDir} for this patient: "
                         f"{', '.join(missing)}.")
    paths = {name: Path(outDir) / files[name] for name in structNames}
    absent = [str(path) for path in paths.values() if not path.is_file()]
    if absent:
        raise ValueError(f"Segment output file(s) not found: {', '.join(absent)}")
    return {name: str(path) for name, path in paths.items()}
