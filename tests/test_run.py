"""Tests 26 and 28 (reworked): running the AI models, then deriving structures and
computing NTCP (run.py).

pyCERR's loaders, the AI model, its import and export, and the dosimetric model are
replaced with stand-ins, so no image data, install or GPU is needed.
"""

import copy
import json
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from validate import logs, run
from validate.core.data_capsule import DataCapsule, FileInfo, PatientRecord
from validate.seg import structures
from validate.seg.structures import StructureDerivation

from conftest import RAW_SETTINGS, writeYaml

AI_MODEL = "CT_HeadAndNeck_OARs"
LABELS = {"*_seg.*": {1: "Left parotid", 2: "Oral cavity"}}


def _struct(name, fileName=""):
    return SimpleNamespace(structureName=name, structureFileName=fileName)


def _names(planC):
    return [s.structureName for s in planC.structure]


def _lastTaskLog(analysisDir):
    """The latest run's task log."""
    return logs.taskLogs(analysisDir)[-1][1]


def _runDir(analysisDir):
    """The latest run's results folder."""
    return analysisDir.parent / _lastTaskLog(analysisDir)["results_dir"]


def _errorLines(errorLog):
    errorLog.close()
    return Path(errorLog.path).read_text().splitlines()


def _provenance(name, installDir, weightsSha256=None):
    return {"number": 3, "name": name, "install_dir": str(installDir), "repo_commit": "abc",
            "repo_user_modified": False, "models_yaml_sha256": "def", "weights_sha256": weightsSha256}


# 28. applyAutoSegToCohort: runs the AI models only

@pytest.fixture
def segment(analysisDir, monkeypatch):
    """Two patients and one AI model. The stand-in AI model writes <pt>_seg.nii.gz,
    unless told to fail for a patient. Returns the calls made, in order."""
    calls = []
    failFor = {}

    def runAIModel(modelNum, record, sessionDir, progressCallback=None, outputDir=None, device=None):
        calls.append(("ai", modelNum, record.pt_id))
        if record.pt_id in failFor:
            raise failFor[record.pt_id]
        (Path(outputDir) / f"{record.pt_id}_seg.nii.gz").write_bytes(b"mask")

    settings = copy.deepcopy(RAW_SETTINGS)
    settings["segment"] = {"ai_models": [AI_MODEL], "install_dir": "/models"}
    writeYaml(analysisDir / "analysis.yaml", settings)
    patients = {ptId: PatientRecord(pt_id=ptId, file_info=FileInfo(data_dir=f"/data/{ptId}"))
                for ptId in ("pt1", "pt2")}
    capsule = DataCapsule(start_from="dicom", model={"name": "Test model", "file": None},
                          ai_models=[AI_MODEL], ai_install_dir="/models", patients=patients)
    monkeypatch.setattr(run, "buildCapsule", lambda path, errorLog=None: capsule)
    monkeypatch.setattr(run.model_registry, "useInstall", lambda num, name, installDir: None)
    monkeypatch.setattr(run.model_registry, "getWeightsHash", lambda num: "w123")
    monkeypatch.setattr(run.logs, "aiModelProvenance", _provenance)
    monkeypatch.setattr(run, "runAIModel", runAIModel)
    monkeypatch.setattr(run.run_utils, "readLabels", lambda outDir, model, installDir: LABELS)
    return SimpleNamespace(dir=analysisDir, calls=calls, failFor=failFor, capsule=capsule)


def _segment(segment, **kwargs):
    errorLog = logs.ErrorLog(segment.dir)
    results = run.applyAutoSegToCohort(str(segment.dir), errorLog, **kwargs)
    return results, _errorLines(errorLog)


def test_segmentRecordsOutputs(segment):
    results, errors = _segment(segment)

    assert results == {"pt1": {AI_MODEL: "ok"}, "pt2": {AI_MODEL: "ok"}}
    assert errors == []
    assert segment.calls == [("ai", 3, "pt1"), ("ai", 3, "pt2")]
    taskLog = _lastTaskLog(segment.dir)
    runDir = taskLog["results_dir"]
    assert taskLog["patients"]["pt1"] == {"status": "OK", "ai_models": {AI_MODEL: {
        "status": "OK", "files": [f"{runDir}/AIseg/pt1/pt1_seg.nii.gz"]}}}
    assert (segment.dir.parent / runDir / "AIseg" / "pt1" / "pt1_seg.nii.gz").exists()
    assert taskLog["task"] == "segment"
    assert taskLog["status"] == logs.FINISHED
    # Labels recorded once, with the AI model's provenance
    assert taskLog["provenance"]["ai_models"] == [{**_provenance(AI_MODEL, "/models", "w123"), "labels": LABELS}]


def test_newRunSegmentsAgain(segment):
    _segment(segment)
    segment.calls.clear()
    results, _ = _segment(segment)

    assert segment.calls == [("ai", 3, "pt1"), ("ai", 3, "pt2")]
    assert len(logs.taskLogs(segment.dir)) == 2


def test_failedPatientDoesNotStopOthers(segment):
    segment.failFor["pt1"] = RuntimeError("GPU out of memory")
    results, errors = _segment(segment)

    assert results == {"pt1": {AI_MODEL: "error: GPU out of memory"}, "pt2": {AI_MODEL: "ok"}}
    assert errors == [f"[ERROR] pt1: {AI_MODEL}: GPU out of memory"]
    assert _lastTaskLog(segment.dir)["patients"]["pt1"] == {
        "status": logs.STATUS_ERROR, "ai_models": {AI_MODEL: {"status": logs.STATUS_ERROR}}}


def test_abortedPatientNotRecordedAndRunStops(segment, monkeypatch):
    aborted = []

    def killedAIModel(*args, **kwargs):
        aborted.append(True)        # the abort kills the AI model's process
        raise RuntimeError("Model inference failed. STDERR: (killed)")

    monkeypatch.setattr(run, "runAIModel", killedAIModel)
    results, errors = _segment(segment, shouldStop=lambda: bool(aborted), isAborted=lambda: bool(aborted))

    assert results == {}
    assert errors == [f"[ERROR] pt1: {AI_MODEL}: {run.ABORTED_MESSAGE}"]
    taskLog = _lastTaskLog(segment.dir)
    assert taskLog["patients"] == {}
    assert taskLog["status"] == logs.STOPPED


def test_resumeSkipsRecordedPatients(segment):
    segment.failFor["pt1"] = RuntimeError("GPU out of memory")
    _segment(segment, shouldStop=lambda: len(segment.calls) == 1)      # stops after pt1 (failed)
    segment.calls.clear()

    results, _ = _segment(segment, resume=True)

    assert segment.calls == [("ai", 3, "pt2")]          # the failed patient is skipped, not retried
    assert results == {"pt2": {AI_MODEL: "ok"}}
    taskLog = _lastTaskLog(segment.dir)
    assert set(taskLog["patients"]) == {"pt2"}
    assert taskLog["resumes_from"] == logs.taskLogs(segment.dir)[0][0].name


def test_noOutputFilesIsAnError(segment, monkeypatch):
    monkeypatch.setattr(run, "runAIModel", lambda *args, **kwargs: None)
    results, errors = _segment(segment)
    assert results["pt1"] == {AI_MODEL: f"error: {AI_MODEL} wrote no output files."}
    assert len(errors) == 2


def test_missingLabelsWarn(segment, monkeypatch):
    def noLabels(outDir, model, installDir):
        raise FileNotFoundError("No labels.json")
    monkeypatch.setattr(run.run_utils, "readLabels", noLabels)
    results, errors = _segment(segment)

    assert results["pt1"] == {AI_MODEL: "ok"}
    taskLog = _lastTaskLog(segment.dir)
    assert taskLog["patients"]["pt1"]["status"] == logs.STATUS_WARNING
    assert taskLog["provenance"]["ai_models"][0]["labels"] is None
    assert errors == [f"[WARNING] pt1: {AI_MODEL}: Could not read {AI_MODEL}'s output labels: No labels.json"]


def test_stopBetweenPatients(segment):
    results, _ = _segment(segment, shouldStop=lambda: "pt1" in {c[2] for c in segment.calls})
    assert list(results) == ["pt1"]
    assert _lastTaskLog(segment.dir)["status"] == logs.STOPPED


def test_modelNotInstalledStopsSetup(segment, monkeypatch):
    def notInstalled(num, name, installDir):
        raise RuntimeError(f"{name} is not installed in {installDir}")
    monkeypatch.setattr(run.model_registry, "useInstall", notInstalled)
    errorLog = logs.ErrorLog(segment.dir)
    with pytest.raises(RuntimeError, match="is not installed"):
        run.applyAutoSegToCohort(str(segment.dir), errorLog)
    assert _errorLines(errorLog) == [f"[ERROR] (setup): {AI_MODEL} is not installed in /models"]
    assert logs.taskLogs(segment.dir) == []         # the run never started


# 26 (reworked). applyModelToCohort: derive structures, then NTCP

@pytest.fixture
def model(tmp_path, analysisDir, monkeypatch):
    """One DICOM patient, a model needing Parotids (existing) and Oral cavity (derived with a
    classic recipe).

    Returns the calls made to the stand-ins, and the model dict NTCP was computed with."""
    calls = []
    seen = {}
    dataDir = tmp_path / "data" / "pt1"
    dataDir.mkdir(parents=True)
    (dataDir / "CT1.dcm").write_bytes(b"\0" * 128 + b"DICM")
    (analysisDir / "model.json").write_text(json.dumps({
        "function": "logitFn",
        "parameters": {"structures": {"Parotids": {"meanDose": {"weight": 1}},
                                      "Oral cavity": {"meanDose": {"weight": 1}}},
                       "concurrentChemo": {"val": 0, "weight": 1}}}))

    settings = copy.deepcopy(RAW_SETTINGS)
    settings["input"]["data_dir"] = str(tmp_path / "data")
    settings["model"]["file"] = str(analysisDir / "model.json")
    settings["structures"] = {"Parotids": {"source": "existing", "name": "Parotid_Total"},
                              "Oral cavity": {"source": "derive"}}
    writeYaml(analysisDir / "analysis.yaml", settings)

    def derive(name):
        def deriveFn(planC, scanNum):
            calls.append(("derive", name))
            planC.structure.append(_struct(name))
            return len(planC.structure) - 1, planC
        return deriveFn

    def runModel(patientModel, doseNum, planC, fSizeIn=None, fNumIn=None):
        seen["model"] = patientModel
        seen["structures"] = _names(planC)
        seen["fractionation"] = (fSizeIn, fNumIn)
        return 0.5

    monkeypatch.setattr(structures, "STRUCTURE_REGISTRY", {
        "Oral cavity": StructureDerivation(deriveFn=derive("Oral cavity"), type="classic"),
        "Parotid AI": StructureDerivation(deriveFn=derive("Parotid AI"), aiModelNum=3,
                                          aiModelName=AI_MODEL, type="AI"),
        "SCRR": StructureDerivation(deriveFn=derive("SCRR"), type="classic"),
    })
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total", str(dataDir / "RS.dcm"))],
        dose=[SimpleNamespace(assocScanUID="uid", doseFileName="RD.dcm")]))
    monkeypatch.setattr(run.cerrScan, "getScanNumFromUID", lambda uid, planC: 0)
    def exportStructure(planC, structNum, record, outDir, structName):
        calls.append(("export", structName))
        return str(outDir / f"pt1_{structName}_autoseg.nii.gz")

    monkeypatch.setattr(run, "_exportStructure", exportStructure)
    monkeypatch.setattr(run.doseModels, "run", runModel)
    return SimpleNamespace(dir=analysisDir, calls=calls, seen=seen, settings=settings, dataDir=dataDir)


def _model(model, **kwargs):
    errorLog = logs.ErrorLog(model.dir)
    resultsDf = run.applyModelToCohort(str(model.dir), errorLog, **kwargs)
    return resultsDf, _errorLines(errorLog)


def _saveSettings(model):
    writeYaml(model.dir / "analysis.yaml", model.settings)


def test_derivedThenNTCP(model):
    resultsDf, errors = _model(model)

    assert errors == []
    assert resultsDf.to_dict("records") == [{"patient_id": "pt1", "ntcp": 0.5, "status": "ok", "message": ""}]
    assert model.calls == [("derive", "Oral cavity"), ("export", "Oral cavity")]
    # The existing structure is used by its name in the data
    assert set(model.seen["model"]["parameters"]["structures"]) == {"Parotid_Total", "Oral cavity"}
    taskLog = _lastTaskLog(model.dir)
    runDir = taskLog["results_dir"]
    # Status and exported files only; the NTCP is in results/<run id>/ntcp.csv
    assert taskLog["patients"]["pt1"] == {
        "status": "OK", "derived_files": {"Oral cavity": f"{runDir}/AIseg/pt1/pt1_Oral cavity_autoseg.nii.gz"}}
    assert taskLog["task"] == "model"
    assert taskLog["outputs"] == [f"{runDir}/ntcp.csv"]
    assert (_runDir(model.dir) / "ntcp.csv").read_text().splitlines() == ["patient_id,ntcp", "pt1,0.5"]


def test_deriveOnlySkipsNTCP(model):
    errorLog = logs.ErrorLog(model.dir)
    resultsDf = run.deriveStructuresForCohort(str(model.dir), errorLog)

    assert _errorLines(errorLog) == []
    assert resultsDf.to_dict("records") == [{"patient_id": "pt1", "status": "ok", "message": ""}]
    assert model.calls == [("derive", "Oral cavity"), ("export", "Oral cavity")]
    assert "model" not in model.seen       # NTCP not computed
    taskLog = _lastTaskLog(model.dir)
    assert taskLog["task"] == "derive"
    assert taskLog["patients"]["pt1"] == {"status": "OK", "derived_files": {
        "Oral cavity": f"{taskLog['results_dir']}/AIseg/pt1/pt1_Oral cavity_autoseg.nii.gz"}}


def test_classicRecipesDerivedInOrder(model):
    model.settings["structures"]["SCRR"] = {"source": "derive"}
    modelJson = json.loads((model.dir / "model.json").read_text())
    modelJson["parameters"]["structures"]["SCRR"] = {"meanDose": {"weight": 1}}
    (model.dir / "model.json").write_text(json.dumps(modelJson))
    _saveSettings(model)
    _model(model)

    derived = [call[1] for call in model.calls if call[0] == "derive"]
    assert sorted(derived) == ["Oral cavity", "SCRR"]


def test_noRecipeStopsSetup(model):
    model.settings["structures"]["Parotids"] = {"source": "derive"}
    _saveSettings(model)
    errorLog = logs.ErrorLog(model.dir)
    with pytest.raises(ValueError, match="No recipe registered to derive: Parotids"):
        run.applyModelToCohort(str(model.dir), errorLog)
    assert _errorLines(errorLog)[0].startswith("[ERROR] (setup): No recipe registered to derive: Parotids")
    assert logs.taskLogs(model.dir) == []           # the run never started


def _useAIRecipe(model, segmentationsDir=None):
    """Add 'Parotid AI' (derived from AI_MODEL's outputs) to the model and settings."""
    modelJson = json.loads((model.dir / "model.json").read_text())
    modelJson["parameters"]["structures"]["Parotid AI"] = {"meanDose": {"weight": 1}}
    (model.dir / "model.json").write_text(json.dumps(modelJson))
    model.settings["structures"]["Parotid AI"] = {"source": "derive"}
    model.settings["input"]["segmentations_dir"] = str(segmentationsDir) if segmentationsDir else None
    model.settings["segment"] = {"ai_models": [], "install_dir": "/models"}
    _saveSettings(model)


def test_structureFromAIOutputsNeedsSegmentations(model):
    _useAIRecipe(model)
    with pytest.raises(ValueError, match="Deriving Parotid AI needs AI model outputs; set input.segmentations_dir"):
        _model(model)


def test_aiOutputsImportedFromSegmentations(model, tmp_path, monkeypatch):
    segmentationsDir = tmp_path / "seg_run" / "AIseg"
    (segmentationsDir / "pt1").mkdir(parents=True)
    _useAIRecipe(model, segmentationsDir)

    def importSeg(aiModel, installDir, outputPath, scanNum, planC):
        model.calls.append(("import", aiModel, installDir, outputPath))
        planC.structure.append(_struct("Left parotid", str(Path(outputPath) / "pt1_seg.nii.gz")))
        return planC

    monkeypatch.setattr(run.run_utils, "importSeg", importSeg)
    resultsDf, errors = _model(model)

    assert errors == []
    assert resultsDf["status"].tolist() == ["ok"]
    assert model.calls[0] == ("import", AI_MODEL, "/models", str(segmentationsDir / "pt1"))
    assert [c[1] for c in model.calls if c[0] == "derive"] == ["Oral cavity", "Parotid AI"]   # classic first
    assert "Left parotid" in model.seen["structures"]


def test_missingAIOutputsIsPatientError(model, tmp_path):
    segmentationsDir = tmp_path / "seg_run" / "AIseg"
    segmentationsDir.mkdir(parents=True)
    _useAIRecipe(model, segmentationsDir)
    resultsDf, errors = _model(model)

    assert resultsDf["status"].tolist() == ["error"]
    assert errors == [f"[ERROR] pt1: NTCP: No AI model outputs for this patient in {segmentationsDir}."]


def test_derivedStructureUsedOverDataCopy(model, monkeypatch):
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total"), _struct("oral cavity")],
        dose=[SimpleNamespace(assocScanUID="uid", doseFileName="RD.dcm")]))
    resultsDf, errors = _model(model)

    assert resultsDf["status"].tolist() == ["ok"]
    assert model.seen["structures"] == ["Parotid_Total", "Oral cavity"]
    assert _lastTaskLog(model.dir)["patients"]["pt1"]["status"] == logs.STATUS_WARNING
    assert errors == ["[WARNING] pt1: Using validate's 'oral cavity' instead of the one in the patient's data."]


def test_existingStructureKeptOverDerived(model, monkeypatch):
    # The settings' existing structure has the same name as a derived one
    model.settings["structures"]["Parotids"] = {"source": "existing", "name": "Oral cavity"}
    _saveSettings(model)
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Oral cavity", "/data/pt1/RS.dcm")],
        dose=[SimpleNamespace(assocScanUID="uid", doseFileName="RD.dcm")]))
    resultsDf, _ = _model(model)

    assert resultsDf["status"].tolist() == ["ok"]
    assert model.seen["structures"] == ["Oral cavity", "Oral cavity"]       # the data's copy is listed first


def test_validateExportsInDataDropped(model, monkeypatch):
    exportFile = str(model.dataDir / "pt1_Oral cavity_autoseg.dcm")
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total", "/data/pt1/RS.dcm"), _struct("Oral cavity", exportFile)],
        dose=[SimpleNamespace(assocScanUID="uid", doseFileName="RD.dcm")]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resultsDf, _ = _model(model)

    assert resultsDf["status"].tolist() == ["ok"]
    assert model.seen["structures"] == ["Parotid_Total", "Oral cavity"]


def test_failedPatientStatusOnly(model, monkeypatch):
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total")], dose=[]))
    resultsDf, errors = _model(model)

    assert _lastTaskLog(model.dir)["patients"]["pt1"]["status"] == logs.STATUS_ERROR
    assert "message" not in _lastTaskLog(model.dir)["patients"]["pt1"]
    assert errors == ["[ERROR] pt1: NTCP: No dose found in plan."]
    assert not (_runDir(model.dir) / "ntcp.csv").exists()


def test_noDoseIsAnError(model, monkeypatch):
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total")], dose=[]))
    resultsDf, _ = _model(model)
    assert resultsDf["message"].tolist() == ["No dose found in plan."]


def test_patientPredictorsFromCsv(model, tmp_path):
    predictorsCsv = tmp_path / "predictors.csv"
    predictorsCsv.write_text("ID,concurrentChemo\npt1,1\n")
    model.settings["input"]["predictors_csv"] = str(predictorsCsv)
    _saveSettings(model)
    _model(model)
    assert model.seen["model"]["parameters"]["concurrentChemo"]["val"] == 1.0


@pytest.mark.parametrize("correctionType, expected", [("frxSize", (2.0, None)), ("frxNum", (None, 35.0))],
                         ids=["fraction size", "fraction number"])
def test_fractionationPassedToModel(model, tmp_path, correctionType, expected):
    modelDict = json.loads((model.dir / "model.json").read_text())
    (model.dir / "model.json").write_text(json.dumps(
        {**modelDict, "fractionCorrect": "Yes", "correctionType": correctionType}))
    planCsv = tmp_path / "plan.csv"
    planCsv.write_text("ID,Prescribed dose (Gy),Fraction size (Gy)\npt1,70,2\n")
    model.settings["input"]["plan_structures_csv"] = str(planCsv)
    _saveSettings(model)

    resultsDf, errors = _model(model)

    assert errors == []
    assert model.seen["fractionation"] == expected


def test_missingFractionationIsAnError(model):
    modelDict = json.loads((model.dir / "model.json").read_text())
    (model.dir / "model.json").write_text(json.dumps(
        {**modelDict, "fractionCorrect": "Yes", "correctionType": "frxSize"}))

    resultsDf, errors = _model(model)

    assert resultsDf["status"].tolist() == ["error"]
    assert "requires fraction-size correction" in errors[0]


# NTCP from pre-computed predictors (Start from: Pre-computed predictors)

@pytest.fixture
def predictorsRun(analysisDir, tmp_path, monkeypatch):
    """Two patients in a predictors CSV (pt2 with a blank cell), no images. The stand-in
    dosimetric model records the predictors it gets and returns 0.3."""
    seen = {}
    (analysisDir / "model.json").write_text(json.dumps({
        "function": "logitFn",
        "parameters": {"structures": {"Parotids": {"meanDose": {"weight": 1}}},
                       "concurrentChemo": {"val": 0, "weight": 1}}}))
    predictorsCsv = tmp_path / "predictors.csv"
    predictorsCsv.write_text("ID,Parotids meanDose,concurrentChemo\npt1,25.5,1\npt2,30,\n")
    settings = copy.deepcopy(RAW_SETTINGS)
    settings["input"].update(start_from="predictors", data_dir=None, predictors_csv=str(predictorsCsv))
    settings["model"]["file"] = str(analysisDir / "model.json")
    writeYaml(analysisDir / "analysis.yaml", settings)

    def runFromPredictors(modelFile, predictors):
        seen[len(seen)] = predictors
        return 0.3

    monkeypatch.setattr(run.doseModels, "runFromPredictors", runFromPredictors)
    return SimpleNamespace(dir=analysisDir, seen=seen)


def test_ntcpFromPredictors(predictorsRun):
    errorLog = logs.ErrorLog(predictorsRun.dir)
    resultsDf = run.applyModelToCohort(str(predictorsRun.dir), errorLog)

    assert _errorLines(errorLog) == []
    assert resultsDf.to_dict("records") == [
        {"patient_id": "pt1", "ntcp": 0.3, "status": "ok", "message": ""},
        {"patient_id": "pt2", "ntcp": 0.3, "status": "ok", "message": ""}]
    # Values used as given; a blank cell is left out (reported by the model as missing)
    assert predictorsRun.seen == {0: {"Parotids meanDose": 25.5, "concurrentChemo": 1.0},
                                  1: {"Parotids meanDose": 30.0}}
    assert _lastTaskLog(predictorsRun.dir)["patients"] == {"pt1": {"status": "OK"}, "pt2": {"status": "OK"}}


def test_resumedModelRunReturnsWholeChain(predictorsRun):
    run.applyModelToCohort(str(predictorsRun.dir), shouldStop=lambda: len(predictorsRun.seen) == 1)
    assert set(_lastTaskLog(predictorsRun.dir)["patients"]) == {"pt1"}

    resultsDf = run.applyModelToCohort(str(predictorsRun.dir), resume=True)

    assert len(predictorsRun.seen) == 2                 # pt1 isn't run again
    assert set(_lastTaskLog(predictorsRun.dir)["patients"]) == {"pt2"}
    assert resultsDf.to_dict("records") == [
        {"patient_id": "pt1", "ntcp": 0.3, "status": "ok", "message": ""},
        {"patient_id": "pt2", "ntcp": 0.3, "status": "ok", "message": ""}]


def test_callerOwnedTaskLogLeftOpen(predictorsRun):
    taskLog = logs.TaskLog.start(str(predictorsRun.dir), "L1")
    run.applyModelToCohort(str(predictorsRun.dir), taskLog=taskLog)

    assert _lastTaskLog(predictorsRun.dir)["status"] == logs.RUNNING
    taskLog.addOutputs([taskLog.resultsDir / "results.xlsx"])
    taskLog.finish()
    assert _lastTaskLog(predictorsRun.dir)["status"] == logs.FINISHED


def test_allExistingNeedsNoDerive(model):
    model.settings["structures"]["Oral cavity"] = {"source": "existing", "name": "OralCavity"}
    _saveSettings(model)
    resultsDf, _ = _model(model)

    assert model.calls == []
    assert resultsDf["message"].tolist() == ["Missing structure(s): OralCavity. Available: Parotid_Total."]


def test_modelStopBetweenPatients(model):
    resultsDf, _ = _model(model, shouldStop=lambda: True)
    assert resultsDf.empty
    assert _lastTaskLog(model.dir)["status"] == logs.STOPPED


# listReqdAISegModels: what the Segment tab lists

# No patients: the run stops before it starts, with the reason

def test_segmentStopsWithNoPatientFolders(segment, tmp_path):
    (tmp_path / "empty").mkdir()
    segment.capsule.cohort_dir, segment.capsule.patients = str(tmp_path / "empty"), {}
    errorLog = logs.ErrorLog(segment.dir)
    with pytest.raises(ValueError, match="No patient folders found in .*empty"):
        run.applyAutoSegToCohort(str(segment.dir), errorLog)
    assert _errorLines(errorLog) == [f"[ERROR] (setup): No patient folders found in {tmp_path / 'empty'}."]
    assert logs.taskLogs(segment.dir) == []         # no run recorded


def test_segmentStopsWhenNoPatientCanBeRead(segment, tmp_path):
    (tmp_path / "cohort" / "pt1").mkdir(parents=True)
    segment.capsule.cohort_dir, segment.capsule.patients = str(tmp_path / "cohort"), {}
    with pytest.raises(ValueError, match="None of the patient folders .* could be read"):
        run.applyAutoSegToCohort(str(segment.dir), logs.ErrorLog(segment.dir))


def test_modelStopsWithNoPatientFolders(model, tmp_path):
    shutil.rmtree(tmp_path / "data" / "pt1")
    with pytest.raises(ValueError, match="No patient folders found in"):
        _model(model)
    assert logs.taskLogs(model.dir) == []           # no run recorded
