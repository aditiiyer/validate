"""Create, read, or modify analysis.yaml, which contains the user configurations for an analysis.

analysis.yaml is written to <output folder>/analysis/. A GUI rewrites it on every selection change once an
output folder is chosen. It is checked (checkSettings) before starting an analysis.

# Example
    gui: xerostomia                # The interface used for analysis; absent outside a GUI
    xerostomia:                    # The GUI's own choices (see valid_settings.GUI_KEYS)
      center_id: ####
      validation_level: L1
    input:                         # Data inputs, listed here only
      start_from: dicom            # dicom | nifti | nrrd | predictors
      data_dir: /data/cohort       # null if start_from: predictors
      predictors_csv: /data/predictors.csv
      plan_structures_csv: null
      segmentations_dir: null      # a Segment output folder: pre-derived structures, for "segmented" ones (seg.tracker)
    compute:
      device: cpu                  # cpu | gpu
    model:
      name: Xerostomia (grade 2+)  # ROE model name
      file: /path/to/Xerostomia (grade 2+).json   # filled in automatically for built-in models
      hyperparameters: {timeMonths: 24}   # only for models that have them (modeling.apply_model.listHyperParams)
    segment:
      ai_models: [CT_HeadAndNeck_OARs]   # AI models to run (cerr.ai_models names)
      install_dir: /models               # required if ai_models is not empty
    structures:
      Parotids: {source: existing, name: Parotid_Total}
      Oral cavity: {source: derive}           # made by a Segment run, with its registered recipe
      Submandibular glands: {source: segmented}   # already made. The Model step reads both from input.segmentations_dir
"""

import hashlib
import json
import os
from pathlib import Path

import yaml

from cerr.roe import dosimetric_models as doseModels
from cerr.ai_models import install_utils

from validate.core.data_capsule import DataCapsule
from validate.core.valid_settings import (TOP_LEVEL_KEYS, GUI_KEYS, PIPELINE_UNIT_KEYS, PIPELINE_FILES,
                                          RAW_DATA_FORMATS, START_FROM_VALUES, DEVICE_VALUES, STRUCTURE_SOURCES) # VALID FIELDS AND SETTINGS


FILE_NAME = "analysis.yaml"

#=================================
# Validate the settings
#=================================

def checkSettings(analysisDict, complete=True):
    """Check analysis.yaml's contents.

    Args:
        analysisDict (dict): the settings.
        complete (bool): True before a run: every setting the run needs must be filled in.
            False while the settings are being chosen: only the values given are checked.

    Raises:
        ValueError: every problem found, one per line.
    """
    problems = []
    if not isinstance(analysisDict, dict):
        found = "it is empty" if analysisDict is None else f"found {type(analysisDict).__name__}"
        raise ValueError(f"Invalid analysis.yaml: expected a mapping of settings, but {found}.")

    # Unknown keys
    for key in sorted(set(analysisDict) - TOP_LEVEL_KEYS):
        problems.append(f"Unknown key '{key}'.")
    for section, allowedKeys in PIPELINE_UNIT_KEYS.items():
        sectionDict = analysisDict.get(section)
        if isinstance(sectionDict, dict):
            for key in sorted(set(sectionDict) - allowedKeys):
                problems.append(f"Unknown key '{section}.{key}'.")

    gui = analysisDict.get("gui")
    problems += _checkGuiSection(analysisDict, gui, complete)
    guiInputs = GUI_KEYS[gui]["inputs"] if gui in GUI_KEYS else ()
    problems += _checkPipelineSection(analysisDict, complete, gui, guiInputs)

    if problems:
        raise ValueError("Invalid analysis.yaml:\n  - " + "\n  - ".join(problems))


def _checkGuiSection(analysisDict, gui, complete):
    """Records issues with the gui key and the GUI's section.

    Args:
        analysisDict (dict): the settings.
        gui (str or None): the settings' gui key.
        complete (bool): see checkSettings.

    Returns:
        list[str]: the problems found.
    """
    problems = []
    if gui is not None and gui not in GUI_KEYS:
        return [f"gui must be one of {sorted(GUI_KEYS)}, got {gui!r}."]
    for other in sorted(set(GUI_KEYS) - {gui}):
        if other in analysisDict:
            problems.append(f"Section '{other}' applies to gui: {other} only.")
    if gui is None:
        return problems
    spec = GUI_KEYS[gui]
    section = analysisDict.get(gui)
    if section is None:
        section = {}
    if not isinstance(section, dict):
        return problems + [f"{gui} must be a mapping of settings, got {section!r}."]
    for key in sorted(set(section) - spec["keys"]):
        problems.append(f"Unknown key '{gui}.{key}'.")
    if complete:
        for key in spec["required"]:
            if section.get(key) in (None, ""):
                problems.append(f"{gui}.{key} is required.")
    return problems


def _checkPipelineSection(analysisDict, complete, gui=None, guiInputs=()):
    """Records issues with the pipeline sections (input, compute, model, segment, structures), including
    the input keys the GUI's runs require (guiInputs).

    Args:
        analysisDict (dict): the settings.
        complete (bool): see checkSettings.
        gui (str or None): the settings' gui key, named in the messages.
        guiInputs (iterable of str): the input keys the GUI's runs require.

    Returns:
        list[str]: the problems found.
    """
    problems = []
    inputs = analysisDict.get("input") or {}
    compute = analysisDict.get("compute") or {}
    segment = analysisDict.get("segment") or {}
    structures = analysisDict.get("structures") or {}
    startFrom = inputs.get("start_from")

    # Required keys
    if complete and startFrom is None:
        problems.append("input.start_from is required.")
    if complete and analysisDict.get("model") is None:
        problems.append("model is required.")

    # Allowed values
    if startFrom is not None and startFrom not in START_FROM_VALUES:
        problems.append(f"input.start_from must be one of {list(START_FROM_VALUES)}, got {startFrom!r}.")
    device = compute.get("device", "cpu")
    if device not in DEVICE_VALUES:
        problems.append(f"compute.device must be one of {list(DEVICE_VALUES)}, got {device!r}.")

    # Check restricted fields
    if startFrom == "predictors":
        if inputs.get("data_dir") is not None:
            problems.append("input.data_dir must be null when start_from is 'predictors'.")
        if complete and inputs.get("predictors_csv") is None:
            problems.append("input.predictors_csv is required when start_from is 'predictors'.")
        for key in ("plan_structures_csv", "segmentations_dir"):
            if inputs.get(key) is not None:
                problems.append(f"input.{key} applies to raw data only; "
                                f"it must be null when start_from is 'predictors'.")
        if structures:
            problems.append("structures apply to raw data only; "
                            "they must be empty when start_from is 'predictors'.")
        if segment.get("ai_models"):
            problems.append("segment.ai_models apply to raw data only; "
                            "they must be empty when start_from is 'predictors'.")
    elif startFrom in RAW_DATA_FORMATS:
        if complete and inputs.get("data_dir") is None:
            problems.append(f"input.data_dir is required when start_from is {startFrom!r}.")
    checkedAbove = {"data_dir"} if startFrom in RAW_DATA_FORMATS else {"predictors_csv"} \
        if startFrom == "predictors" else set()
    for key in guiInputs:
        if complete and key not in checkedAbove and inputs.get(key) in (None, ""):
            problems.append(f"input.{key} is required for gui: {gui}.")

    # AI models
    aiModels = segment.get("ai_models") or []
    if not isinstance(aiModels, list):
        problems.append(f"segment.ai_models must be a list, got {aiModels!r}.")
        aiModels = []
    for aiModel in aiModels:
        try:
            install_utils.getModel(aiModel)
        except ValueError as exc:
            problems.append(f"segment.ai_models: {exc}")
    if complete and aiModels and segment.get("install_dir") is None:
        problems.append("segment.install_dir is required when segment.ai_models is not empty.")

    # Structure sources
    for structName, recipe in structures.items():
        source = (recipe or {}).get("source")
        if source not in STRUCTURE_SOURCES:
            problems.append(f"structures.{structName}.source must be one of "
                            f"{list(STRUCTURE_SOURCES)}, got {source!r}.")
    segmented = [name for name, recipe in structures.items() if (recipe or {}).get("source") == "segmented"]
    if complete and segmented and not inputs.get("segmentations_dir"):
        problems.append(f"input.segmentations_dir is required for 'segmented' structures ({', '.join(segmented)}).")
    return problems

#=================================
# Load/save settings
#=================================
def readSettings(analysisDir):
    """Return the settings in analysisDir's analysis.yaml, or None if there are none yet.

    Args:
        analysisDir (str): <output folder>/analysis.

    Returns:
        dict: the settings, unchecked (see checkSettings).
    """
    path = os.path.join(analysisDir, FILE_NAME)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return yaml.safe_load(f)


def saveSettings(analysisDict, analysisDir):
    """Write analysisDict to analysisDir's analysis.yaml, replacing any earlier settings.

    The settings may be incomplete (checkSettings with complete=False); a run checks them in full.

    Args:
        analysisDict (dict): the settings. A model given by name only has its parameter file filled in.
        analysisDir (str): <output folder>/analysis, created if needed.

    Returns:
        str: path to analysis.yaml.

    Raises:
        ValueError: a setting given is invalid; nothing is written.
    """
    analysisDict = {**analysisDict}
    model = dict(analysisDict.get("model") or {})
    if model.get("name") and not model.get("file"):
        model["file"] = doseModels.mapModelToFile(model["name"])
        analysisDict["model"] = model
    checkSettings(analysisDict, complete=False)

    os.makedirs(analysisDir, exist_ok=True)
    path = os.path.join(analysisDir, FILE_NAME)
    # Write to a temporary file and rename, so a crash never leaves a partial file
    tmpPath = path + ".tmp"
    with open(tmpPath, "w") as f:
        yaml.safe_dump(analysisDict, f, sort_keys=False)
    os.replace(tmpPath, path)
    return path


def sampleSettingsDir():
    """Path to the folder of sample settings files (tutorials/sample_settings).

    Returns:
        str: the folder's path.
    """
    return str(Path(__file__).resolve().parents[2] / "tutorials" / "sample_settings")


#=======================================
# Settings <===> DataCapsule
#======================================
def toAnalysisDict(dataCapsule):
    """Returns the analysis-level fields of dataCapsule.

    Args:
        dataCapsule (DataCapsule): analysis-level settings.

    Returns:
        dict: the input, compute, model, segment and structures sections of analysis.yaml.
    """
    model = dict(dataCapsule.model)
    if not model.get("file"):
        model["file"] = doseModels.mapModelToFile(model["name"])

    analysisDict = {
        "input": {
            "start_from": dataCapsule.start_from,
            "data_dir": dataCapsule.cohort_dir,
            "predictors_csv": dataCapsule.predictors_csv,
            "plan_structures_csv": dataCapsule.plan_structures_csv,
        },
        "compute": {"device": dataCapsule.device},
        "model": {"name": model.get("name"), "file": model["file"]},
        "segment": {"ai_models": list(dataCapsule.ai_models), "install_dir": dataCapsule.ai_install_dir},
        "structures": dataCapsule.structures,
    }
    return analysisDict


def toDataCapsule(path):
    """Read and translate analysis.yaml into DataCapsule.

    Args:
        path (str): path to analysis.yaml.

    Returns:
        DataCapsule: analysis-level settings, with no patients yet.

    Raises:
        ValueError: the settings are incomplete or invalid (see checkSettings).
    """
    with open(path, "r") as f:
        analysisDict = yaml.safe_load(f)
    checkSettings(analysisDict)
    inputs = analysisDict.get("input", {})
    return DataCapsule(
        start_from=inputs["start_from"],
        model=analysisDict["model"],
        device=(analysisDict.get("compute") or {}).get("device", "cpu"),
        ai_models=list((analysisDict.get("segment") or {}).get("ai_models") or []),
        ai_install_dir=(analysisDict.get("segment") or {}).get("install_dir"),
        cohort_dir=inputs.get("data_dir"),
        predictors_csv=inputs.get("predictors_csv"),
        plan_structures_csv=inputs.get("plan_structures_csv"),
        structures=analysisDict.get("structures") or {},
    )


#=======================================
# Provenance
#======================================
def analysisHash(path):
    """Return the SHA-256 of analysis.yaml's exact bytes, for run_log.yaml.

    Args:
        path (str): path to analysis.yaml.

    Returns:
        str: hex digest.
    """
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def inputFileHashes(analysisDict):
    """SHA-256 of each input file the settings name (PIPELINE_FILES in the input section).

    Args:
        analysisDict (dict or None): the settings.

    Returns:
        dict: {"<section>.<key>": SHA-256, or None if the file doesn't exist}, for each key given.
    """
    inputs = (analysisDict or {}).get("input") or {}
    named = {f"input.{key}": inputs.get(key) for key in PIPELINE_FILES}
    return {key: _fileSha256(path) if path and os.path.isfile(path) else None
            for key, path in named.items() if path}


def settingsHash(analysisDict):
    """SHA-256 of the settings and of the input files they name (inputFileHashes), in canonical
    form, so formatting, key order and comments don't change it. A run resumes another only if
    their settings hashes match.

    Args:
        analysisDict (dict): the settings.

    Returns:
        str: hex digest.
    """
    canonical = json.dumps({"settings": analysisDict, "input_files": inputFileHashes(analysisDict)},
                           sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fileSha256(path):
    """SHA-256 of a file's contents.

    Args:
        path (str): the file.

    Returns:
        str: hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
