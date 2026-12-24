"""Reading, checking and saving analysis.yaml (core/analysis.py)."""

import copy

import pytest

from validate.core import analysis
from validate.core.data_capsule import DataCapsule

from conftest import RAW_SETTINGS, writeYaml


# A valid analysis.yaml loads into a DataCapsule

def _rawSettings():
    settings = copy.deepcopy(RAW_SETTINGS)
    settings["input"]["plan_structures_csv"] = "/data/plan.csv"
    settings["compute"] = {"device": "gpu"}
    settings["segment"] = {"ai_models": ["CT_HeadAndNeck_OARs"], "install_dir": "/models"}
    settings["structures"] = {"Parotids": {"source": "existing", "name": "Parotid_Total"},
                              "Oral cavity": {"source": "derive"}}
    return settings


PREDICTORS_SETTINGS = {"input": {"start_from": "predictors", "data_dir": None,
                                 "predictors_csv": "/data/predictors.csv"},
                       "model": {"name": "Test model"}}


@pytest.mark.parametrize("settings, expected", [
    (_rawSettings(), {"start_from": "dicom", "cohort_dir": "/data/cohort", "plan_structures_csv": "/data/plan.csv",
                      "predictors_csv": None, "device": "gpu", "ai_models": ["CT_HeadAndNeck_OARs"],
                      "ai_install_dir": "/models", "model": {"name": "Test model", "file": None},
                      "structures": _rawSettings()["structures"], "patients": {}}),
    (PREDICTORS_SETTINGS, {"start_from": "predictors", "cohort_dir": None, "predictors_csv": "/data/predictors.csv",
                           "device": "cpu", "ai_models": [], "structures": {}}),    # defaults for left-out sections
], ids=["raw data", "pre-computed predictors"])
def test_settingsLoadIntoCapsule(tmp_path, settings, expected):
    capsule = analysis.toDataCapsule(writeYaml(tmp_path / "analysis.yaml", settings))
    assert isinstance(capsule, DataCapsule)
    assert {key: getattr(capsule, key) for key in expected} == expected


def test_guiSettingsPass():
    analysis.checkSettings(RIL_SETTINGS)


@pytest.mark.parametrize("content, message", [("", "it is empty"), ("- dicom\n", "found list")],
                         ids=["empty file", "not a mapping"])
def test_unreadableSettingsFileRaises(tmp_path, content, message):
    path = tmp_path / "analysis.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        analysis.toDataCapsule(path)


# Clear errors for invalid settings

def _set(path, value):
    """Return a function that sets settings[a][b]... = value (path "a.b")."""
    def edit(settings):
        *parents, key = path.split(".")
        target = settings
        for parent in parents:
            target = target[parent]
        target[key] = value
    return edit


def _delete(path):
    def edit(settings):
        *parents, key = path.split(".")
        target = settings
        for parent in parents:
            target = target[parent]
        del target[key]
    return edit


def _predictorsMode(settings):
    settings["input"].update(start_from="predictors", data_dir=None,
                             predictors_csv="/data/predictors.csv")


INVALID_CASES = {
    "missing start_from": (_delete("input.start_from"), "input.start_from is required."),
    "missing model": (_delete("model"), "model is required."),
    "unknown top-level key": (_set("extra", 1), "Unknown key 'extra'."),
    "unknown section key": (_set("input.foo", 1), "Unknown key 'input.foo'."),
    "bad start_from": (_set("input.start_from", "dcm"), "input.start_from must be one of"),
    "bad device": (_set("compute.device", "tpu"), "compute.device must be one of"),
    "raw data without data_dir": (_set("input.data_dir", None), "input.data_dir is required"),
    "predictors with data_dir": (lambda s: (_predictorsMode(s), _set("input.data_dir", "/x")(s)),
                                 "input.data_dir must be null"),
    "predictors without predictors_csv": (lambda s: (_predictorsMode(s), _set("input.predictors_csv", None)(s)),
                                          "input.predictors_csv is required"),
    "predictors with segmentations_dir": (lambda s: (_predictorsMode(s), _set("input.segmentations_dir", "/seg")(s)),
                                          "input.segmentations_dir applies to raw data only"),
    "predictors with ai_models": (lambda s: (_predictorsMode(s),
                                             _set("segment", {"ai_models": ["CT_HeadAndNeck_OARs"],
                                                              "install_dir": "/models"})(s)),
                                  "segment.ai_models apply to raw data only"),
    "ai_models without install_dir": (_set("segment.ai_models", ["CT_HeadAndNeck_OARs"]),
                                      "segment.install_dir is required"),
    "ai_models not a list": (lambda s: (_set("segment.ai_models", "CT_HeadAndNeck_OARs")(s),
                                        _set("segment.install_dir", "/models")(s)),
                             "segment.ai_models must be a list"),
    "unknown ai model": (lambda s: (_set("segment.ai_models", ["NoSuchModel"])(s),
                                    _set("segment.install_dir", "/models")(s)),
                         "segment.ai_models: Unknown model: 'NoSuchModel'"),
    "ai model not supported via pyCERR": (lambda s: (_set("segment.ai_models", ["CT_Lung_SMIT"])(s),
                                                     _set("segment.install_dir", "/models")(s)),
                                          "is not yet supported via pyCERR"),
    "bad structure source": (_set("structures", {"Parotids": {"source": "ai"}}),
                             "structures.Parotids.source must be one of ['existing', 'derive', 'segmented']"),
}



# GUI sections: each GUI's selections, checked per GUI

RIL_SELECTIONS = {"center_id": "MSK", "validation_level": "L1", "fractionation_correction": "No"}
RIL_SETTINGS = {"gui": "ril", "ril": RIL_SELECTIONS, "model": {"name": "B1"},
                "input": {"start_from": "predictors", "predictors_csv": "/data/ril.csv"}}


GUI_INVALID_CASES = {
    "unknown gui": ({**RIL_SETTINGS, "gui": "lung"},
                    "gui must be one of ['ril', 'segmentation', 'xerostomia'], got 'lung'."),
    "another GUI's section": ({**RIL_SETTINGS, "xerostomia": {}}, "Section 'xerostomia' applies to gui: xerostomia only."),
    "unknown key": ({**RIL_SETTINGS, "ril": {**RIL_SELECTIONS, "colour": "red"}}, "Unknown key 'ril.colour'."),
    "input listed in the GUI's section": ({**RIL_SETTINGS, "ril": {**RIL_SELECTIONS, "input_data": "/data/ril.csv"}},
                                          "Unknown key 'ril.input_data'."),
    "required key blank": ({**RIL_SETTINGS, "ril": {**RIL_SELECTIONS, "center_id": ""}}, "ril.center_id is required."),
    "GUI without shared sections": ({"gui": "ril", "ril": RIL_SELECTIONS}, "input.start_from is required."),
    "input the GUI needs missing": ({**copy.deepcopy(RAW_SETTINGS), "gui": "xerostomia",
                                     "xerostomia": {"center_id": "UMCG", "validation_level": "L1"}},
                                    "input.predictors_csv is required for gui: xerostomia."),
}


def _edited(edit):
    settings = copy.deepcopy(RAW_SETTINGS)
    edit(settings)
    return settings


ALL_INVALID_CASES = {**{name: (_edited(edit), message) for name, (edit, message) in INVALID_CASES.items()},
                     **GUI_INVALID_CASES}


@pytest.mark.parametrize("settings, message", ALL_INVALID_CASES.values(), ids=ALL_INVALID_CASES.keys())
def test_invalidSettingsRaise(settings, message):
    with pytest.raises(ValueError, match="Invalid analysis.yaml") as excInfo:
        analysis.checkSettings(settings)
    assert message in str(excInfo.value)


def test_incompleteSettingsPassWhileChoosing():
    """Incomplete settings pass while selections are made; the full check before a run reports
    every problem together."""
    settings = {"gui": "xerostomia", "xerostomia": {"validation_level": "L1"}, "input": {"start_from": "dicom"}}
    analysis.checkSettings(settings, complete=False)
    with pytest.raises(ValueError) as excInfo:
        analysis.checkSettings(settings)
    for message in ("xerostomia.center_id is required.", "input.data_dir is required", "model is required."):
        assert message in str(excInfo.value)


# Saving settings

def test_saveSettingsReplacesEarlierSettings(tmp_path):
    analysis.saveSettings({"gui": "ril", "ril": {"center_id": "MSK"}}, tmp_path)      # incomplete is accepted
    settings = copy.deepcopy(RAW_SETTINGS)
    settings["model"]["file"] = "/models/test.json"

    path = analysis.saveSettings(settings, tmp_path)

    assert path == str(tmp_path / analysis.FILE_NAME)
    assert analysis.readSettings(tmp_path) == settings
    assert not (tmp_path / (analysis.FILE_NAME + ".tmp")).exists()


def test_saveSettingsFillsBuiltInModelFile(tmp_path):
    settings = copy.deepcopy(RAW_SETTINGS)
    settings["model"] = {"name": "Xerostomia (grade 2+)", "file": None}
    analysis.saveSettings(settings, tmp_path)
    modelFile = analysis.readSettings(tmp_path)["model"]["file"]
    assert modelFile.endswith(".json")
    assert settings["model"]["file"] is None        # the caller's dict is left unchanged


def test_saveSettingsRefusesInvalidValue(tmp_path):
    with pytest.raises(ValueError, match="compute.device must be one of"):
        analysis.saveSettings({"compute": {"device": "tpu"}}, tmp_path)
    assert analysis.readSettings(tmp_path) is None


# Settings hash: the settings and the input files they name

def _reordered(settings, csvPath):
    return dict(reversed(list(settings.items())))


def _modelChanged(settings, csvPath):
    return {**settings, "model": {"name": "B2"}}


def _csvChanged(settings, csvPath):
    csvPath.write_text("patient_id,mld\n1,11\n")
    return settings


@pytest.mark.parametrize("change, hashChanges", [(_reordered, False), (_modelChanged, True), (_csvChanged, True)],
                         ids=["key order", "the model", "input CSV content"])
def test_settingsHash(tmp_path, change, hashChanges):
    csvPath = tmp_path / "ril.csv"
    csvPath.write_text("patient_id,mld\n1,10\n")
    settings = {**RIL_SETTINGS, "input": {"start_from": "predictors", "predictors_csv": str(csvPath)}}
    before = analysis.settingsHash(settings)
    assert (analysis.settingsHash(change(settings, csvPath)) != before) == hashChanges
