"""Create, read, or modify analysis.yaml, which contains the user configurations for an analysis.

analysis.yaml is in <output folder>/analysis/. A GUI rewrites it on every selection change once an
output folder is chosen, so it may be incomplete; a run checks it (checkSettings) before starting.

    gui: xerostomia                # the GUI that wrote it (a key of GUI_SECTIONS); absent outside a GUI
    xerostomia:                    # that GUI's selections (see GUI_SECTIONS)
      center_id: UMCG
      stage: L1
      data_dir: /data/cohort
      predictors_csv: /data/predictors.csv
      plan_info_csv: null
    input:
      start_from: dicom            # dicom | nifti | nrrd | predictors
      data_dir: /data/cohort       # null if start_from: predictors
      predictors_csv: null
      plan_structures_csv: null
      outcomes_csv: null
      segmentations_dir: null      # AI model outputs, one subfolder per patient (e.g. results/<run id>/AIseg)
    compute:
      device: cpu                  # cpu | gpu
    model:
      name: Xerostomia (grade 2+)  # ROE model name
      file: /path/to/Xerostomia (grade 2+).json   # filled in automatically for built-in models
    segment:
      ai_models: [CT_HeadAndNeck_OARs]   # AI models to run (cerr.ai_models names)
      install_dir: /models               # required if ai_models is not empty
    structures:
      Parotids: {source: existing, name: Parotid_Total}
      Oral cavity: {source: derive}
"""

import hashlib
import json
import os
import yaml

from cerr.roe import dosimetric_models as doseModels
from cerr.ai_models import install_utils

from validate.core.data_capsule import DataCapsule


# VALID FIELDS AND SETTINGS
FILE_NAME = "analysis.yaml"

PIPELINE_KEYS = {"input", "compute", "model", "segment", "structures"}

# Each GUI's section: its allowed keys, the keys a run requires, the keys naming input files (their
# SHA-256 is part of the settings hash), and whether its runs use the pipeline sections (validate.run).
GUI_SECTIONS = {
    "ril": {"keys": {"center_id", "model", "validation_level", "input_data", "fractionation_correction",
                     "alpha_beta_gy", "subpopulation"},
            "required": ("center_id", "model", "validation_level", "input_data", "fractionation_correction"),
            "files": ("input_data",),
            "pipeline": False},
    "xerostomia": {"keys": {"center_id", "stage", "data_dir", "predictors_csv", "plan_info_csv"},
                   "required": ("center_id", "stage", "data_dir", "predictors_csv"),
                   "files": ("predictors_csv", "plan_info_csv"),
                   "pipeline": True},
}
TOP_LEVEL_KEYS = PIPELINE_KEYS | {"gui"} | set(GUI_SECTIONS)
# Pipeline input files whose SHA-256 is part of the settings hash
PIPELINE_FILES = ("predictors_csv", "plan_structures_csv", "outcomes_csv")
SECTION_KEYS = {
    "input": {"start_from", "data_dir", "predictors_csv", "plan_structures_csv", "outcomes_csv",
              "segmentations_dir"},
    "compute": {"device"},
    "model": {"name", "file"},
    "segment": {"ai_models", "install_dir"},
}
RAW_DATA_FORMATS = ("dicom", "nifti", "nrrd")
START_FROM_VALUES = RAW_DATA_FORMATS + ("predictors",)
DEVICE_VALUES = ("cpu", "gpu")
STRUCTURE_SOURCES = ("existing", "derive")

# The settings each pipeline tab's results depend on (see tabSettings).
TAB_SETTINGS = {
    "segment": {"input": ("start_from", "data_dir", "plan_structures_csv"), "compute": ("device",),
                "segment": ("ai_models", "install_dir")},
    "model": {"input": None, "structures": None},
}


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
    for section, allowedKeys in SECTION_KEYS.items():
        sectionDict = analysisDict.get(section)
        if isinstance(sectionDict, dict):
            for key in sorted(set(sectionDict) - allowedKeys):
                problems.append(f"Unknown key '{section}.{key}'.")

    gui = analysisDict.get("gui")
    problems += _guiProblems(analysisDict, gui, complete)
    usesPipeline = gui not in GUI_SECTIONS or GUI_SECTIONS[gui]["pipeline"]
    if usesPipeline or any(analysisDict.get(section) for section in PIPELINE_KEYS):
        problems += _pipelineProblems(analysisDict, complete and usesPipeline)

    if problems:
        raise ValueError("Invalid analysis.yaml:\n  - " + "\n  - ".join(problems))


def _guiProblems(analysisDict, gui, complete):
    """Problems with the gui key and the GUI's section."""
    problems = []
    if gui is not None and gui not in GUI_SECTIONS:
        return [f"gui must be one of {sorted(GUI_SECTIONS)}, got {gui!r}."]
    for other in sorted(set(GUI_SECTIONS) - {gui}):
        if other in analysisDict:
            problems.append(f"Section '{other}' applies to gui: {other} only.")
    if gui is None:
        return problems
    spec = GUI_SECTIONS[gui]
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


def _pipelineProblems(analysisDict, complete):
    """Problems with the pipeline sections (input, compute, model, segment, structures)."""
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
    return problems


def toAnalysisDict(dataCapsule):
    """Returns the analysis-level fields of dataCapsule.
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
            "outcomes_csv": dataCapsule.outcomes_csv,
        },
        "compute": {"device": dataCapsule.device},
        "model": {"name": model.get("name"), "file": model["file"]},
        "segment": {"ai_models": list(dataCapsule.ai_models), "install_dir": dataCapsule.ai_install_dir},
        "structures": dataCapsule.structures,
    }
    return analysisDict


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


def tabSettings(analysisDict, tab):
    """The part of the settings a tab's results depend on (see TAB_SETTINGS).

    Args:
        analysisDict (dict): the analysis settings.
        tab (str): "segment" or "model".

    Returns:
        dict: {section: {key: value}} or {section: whole section}.
    """
    selected = {}
    for section, keys in TAB_SETTINGS[tab].items():
        sectionDict = (analysisDict or {}).get(section) or {}
        selected[section] = sectionDict if keys is None else {key: sectionDict.get(key) for key in keys}
    return selected


def toDataCapsule(path):
    """Read and translate analysis.yaml into DataCapsule."""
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
        outcomes_csv=inputs.get("outcomes_csv"),
        structures=analysisDict.get("structures") or {},
    )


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
    """SHA-256 of each input file the settings name (GUI_SECTIONS files, PIPELINE_FILES).

    Returns:
        dict: {"<section>.<key>": SHA-256, or None if the file doesn't exist}, for each key given.
    """
    named = {}
    gui = (analysisDict or {}).get("gui")
    if gui in GUI_SECTIONS:
        section = analysisDict.get(gui) or {}
        named.update({f"{gui}.{key}": section.get(key) for key in GUI_SECTIONS[gui]["files"]})
    inputs = (analysisDict or {}).get("input") or {}
    named.update({f"input.{key}": inputs.get(key) for key in PIPELINE_FILES})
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
