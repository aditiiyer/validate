"""Running the AI models, then deriving structures and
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


# runAISeg: runs the AI models only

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
    results = run.runAISeg(str(segment.dir), errorLog, **kwargs)
    return results, _errorLines(errorLog)


def test_segmentRecordsOutputs(segment):
    results, errors = _segment(segment)

    assert results == {"pt1": {AI_MODEL: "ok"}, "pt2": {AI_MODEL: "ok"}}
    assert errors == []
    assert segment.calls == [("ai", 3, "pt1"), ("ai", 3, "pt2")]
    taskLog = _lastTaskLog(segment.dir)
    runDir = taskLog["results_dir"]
    assert taskLog["patients"]["pt1"] == {"status": "OK", "ai_models": {AI_MODEL: {
        "status": "OK", "files": [f"{runDir}/segmentations/pt1/pt1_seg.nii.gz"]}}}
    assert (segment.dir.parent / runDir / "segmentations" / "pt1" / "pt1_seg.nii.gz").exists()
    assert taskLog["task"] == "segment"
    assert taskLog["status"] == logs.FINISHED
    # Labels recorded once, with the AI model's provenance
    assert taskLog["provenance"]["ai_models"] == [{**_provenance(AI_MODEL, "/models", "w123"), "labels": LABELS}]


def test_aiModelsArgumentReplacesTheSettings(segment):
    results, errors = _segment(segment, aiModels=["CT_HN_SMIT"])

    assert errors == []
    assert results == {"pt1": {"CT_HN_SMIT": "ok"}, "pt2": {"CT_HN_SMIT": "ok"}}
    # Logged as the run's settings, so resuming needs the same AI models
    assert _lastTaskLog(segment.dir)["settings"]["segment"]["ai_models"] == ["CT_HN_SMIT"]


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

    assert logs.taskLogs(segment.dir)[0][1]["status"] == logs.STOPPED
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


def _notInstalled(segment, tmp_path, monkeypatch):
    def useInstall(num, name, installDir):
        raise RuntimeError(f"{name} is not installed in {installDir}")
    monkeypatch.setattr(run.model_registry, "useInstall", useInstall)
    return f"{AI_MODEL} is not installed in /models"


def _noPatientFolders(segment, tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    segment.capsule.cohort_dir, segment.capsule.patients = str(tmp_path / "empty"), {}
    return f"No patient folders found in {tmp_path / 'empty'}."


def _noPatientReadable(segment, tmp_path, monkeypatch):
    (tmp_path / "cohort" / "pt1").mkdir(parents=True)
    segment.capsule.cohort_dir, segment.capsule.patients = str(tmp_path / "cohort"), {}
    return "None of the patient folders"


@pytest.mark.parametrize("arrange", [_notInstalled, _noPatientFolders, _noPatientReadable],
                         ids=["AI model not installed", "no patient folders", "no patient readable"])
def test_segmentSetupErrorStopsBeforeRun(segment, tmp_path, monkeypatch, arrange):
    message = arrange(segment, tmp_path, monkeypatch)
    errorLog = logs.ErrorLog(segment.dir)
    with pytest.raises((RuntimeError, ValueError)):
        run.runAISeg(str(segment.dir), errorLog)
    assert _errorLines(errorLog)[0].startswith(f"[ERROR] (setup): {message}")
    assert logs.taskLogs(segment.dir) == []         # the run never started


# applyModelToCohort: NTCP from structures in the data or a Segment output

SAVED_ORAL_CAVITY = "results/r1/segmentations/pt1/pt1_Oral cavity_autoseg.nii.gz"


def _writeSegmentOutput(outDir, patients):
    """A Segment output folder whose manifest lists patients ({id: files}), with the files."""
    for files in patients.values():
        for path in files.values():
            (outDir / path).parent.mkdir(parents=True, exist_ok=True)
            (outDir / path).write_bytes(b"mask")
    (outDir / "analysis").mkdir(parents=True, exist_ok=True)
    writeYaml(outDir / "analysis" / "segmentation.yaml", {
        "data_dir": "/data", "structures": {"Oral cavity": {"source": "derive", "method": "built-in"}},
        "patients": {ptId: {"status": "OK", "files": files} for ptId, files in patients.items()}})


@pytest.fixture
def model(tmp_path, analysisDir, monkeypatch):
    """One DICOM patient, a model needing Parotids (existing) and Oral cavity (derived with a
    classic recipe, and already saved in the Segment output model.segDir).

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
    segDir = tmp_path / "seg_out"
    _writeSegmentOutput(segDir, {"pt1": {"Oral cavity": SAVED_ORAL_CAVITY}})
    settings["input"]["segmentations_dir"] = str(segDir)
    writeYaml(analysisDir / "analysis.yaml", settings)

    def loadNiiStructure(niiPath, scanNum, planC, labels_dict=None):
        calls.append(("load", niiPath, labels_dict))
        planC.structure.append(_struct("Oral cavity"))
        return planC

    def derive(name):
        def deriveFn(planC, scanNum):
            calls.append(("derive", name))
            planC.structure.append(_struct(name))
            return len(planC.structure) - 1, planC
        return deriveFn

    def runModel(patientModel, doseNum, planC, fSizeIn=None, fNumIn=None, hyperParams=None):
        seen["model"] = patientModel
        seen["hyperParams"] = hyperParams
        seen["structures"] = _names(planC)
        seen["fractionation"] = (fSizeIn, fNumIn)
        return 0.5

    monkeypatch.setattr(structures, "STRUCTURE_REGISTRY", {
        "Oral cavity": StructureDerivation(deriveFn=derive("Oral cavity"), type="classic"),
        "Parotid AI": StructureDerivation(deriveFn=derive("Parotid AI"), aiModelName=AI_MODEL, type="AI"),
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
    monkeypatch.setattr(run.pc, "loadNiiStructure", loadNiiStructure)
    monkeypatch.setattr(run.doseModels, "run", runModel)
    return SimpleNamespace(dir=analysisDir, calls=calls, seen=seen, settings=settings, dataDir=dataDir, segDir=segDir)


def _model(model, **kwargs):
    errorLog = logs.ErrorLog(model.dir)
    resultsDf = run.applyModelToCohort(str(model.dir), errorLog, **kwargs)
    return resultsDf, _errorLines(errorLog)


def _saveSettings(model):
    writeYaml(model.dir / "analysis.yaml", model.settings)


@pytest.mark.parametrize("source", ["derive", "segmented"])
def test_ntcpFromSavedStructures(model, source):
    model.settings["structures"]["Oral cavity"] = {"source": source}
    _saveSettings(model)
    resultsDf, errors = _model(model)

    assert errors == []
    assert resultsDf.to_dict("records") == [{"patient_id": "pt1", "ntcp": 0.5, "status": "ok", "message": ""}]
    # Read from the Segment output, not derived
    assert model.calls == [("load", str(model.segDir / SAVED_ORAL_CAVITY), {"Oral cavity": 1})]
    # The existing structure is used by its name in the data
    assert set(model.seen["model"]["parameters"]["structures"]) == {"Parotid_Total", "Oral cavity"}
    taskLog = _lastTaskLog(model.dir)
    runDir = taskLog["results_dir"]
    # Status only; the NTCP is in results/<run id>/ntcp.csv
    assert taskLog["patients"]["pt1"] == {"status": "OK"}
    assert taskLog["task"] == "model"
    assert taskLog["outputs"] == [f"{runDir}/ntcp.csv"]
    assert (_runDir(model.dir) / "ntcp.csv").read_text().splitlines() == ["patient_id,ntcp", "pt1,0.5"]


def _useAIRecipe(model):
    """Add 'Parotid AI' (derived from AI_MODEL's outputs) to the model and settings."""
    modelJson = json.loads((model.dir / "model.json").read_text())
    modelJson["parameters"]["structures"]["Parotid AI"] = {"meanDose": {"weight": 1}}
    (model.dir / "model.json").write_text(json.dumps(modelJson))
    model.settings["structures"]["Parotid AI"] = {"source": "derive"}
    model.settings["segment"] = {"ai_models": [], "install_dir": "/models"}
    _saveSettings(model)


def _noSegmentations(model, tmp_path):
    model.settings["input"]["segmentations_dir"] = None
    _saveSettings(model)
    return "Required structures missing from input.segmentations_dir: Oral cavity."


def _hyperParamNotChosen(model, tmp_path):
    _addHyperParam(model)
    return "No value supplied for hyperparameter(s): timeMonths"


def _addHyperParam(model):
    modelJson = json.loads((model.dir / "model.json").read_text())
    modelJson["hyperParameters"] = {"timeMonths": {"desc": {"12 months": 12, "24 months": 24}}}
    (model.dir / "model.json").write_text(json.dumps(modelJson))


def _noModelPatientFolders(model, tmp_path):
    shutil.rmtree(tmp_path / "data" / "pt1")
    return "No patient folders found in"


@pytest.mark.parametrize("arrange", [_noSegmentations, _hyperParamNotChosen, _noModelPatientFolders],
                         ids=["structure not pre-derived", "hyperparameter not chosen", "no patient folders"])
def test_modelSetupErrorStopsBeforeRun(model, tmp_path, arrange):
    message = arrange(model, tmp_path)
    errorLog = logs.ErrorLog(model.dir)
    with pytest.raises(ValueError):
        run.applyModelToCohort(str(model.dir), errorLog)
    assert _errorLines(errorLog)[0].startswith(f"[ERROR] (setup): {message}")
    assert logs.taskLogs(model.dir) == []           # the run never started


def test_hyperParamsPassedToModel(model):
    _addHyperParam(model)
    model.settings["model"]["hyperparameters"] = {"timeMonths": 24}
    _saveSettings(model)
    _model(model)
    assert model.seen["hyperParams"] == {"timeMonths": 24}


def test_savedStructureUsedOverDataCopy(model, monkeypatch):
    monkeypatch.setattr(run, "loadPatientPlanC", lambda record: SimpleNamespace(
        structure=[_struct("Parotid_Total"), _struct("oral cavity")],
        dose=[SimpleNamespace(assocScanUID="uid", doseFileName="RD.dcm")]))
    resultsDf, errors = _model(model)

    assert resultsDf["status"].tolist() == ["ok"]
    assert model.seen["structures"] == ["Parotid_Total", "Oral cavity"]
    assert _lastTaskLog(model.dir)["patients"]["pt1"]["status"] == logs.STATUS_WARNING
    assert errors == ["[WARNING] pt1: Using validate's 'oral cavity' instead of the one in the patient's data."]


def test_existingStructureKeptOverSaved(model, monkeypatch):
    # The settings' existing structure has the same name as a saved one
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
    assert resultsDf["message"].tolist() == ["No dose found in plan."]
    assert not (_runDir(model.dir) / "ntcp.csv").exists()


def test_patientPredictorsFromCsv(model, tmp_path):
    predictorsCsv = tmp_path / "predictors.csv"
    predictorsCsv.write_text("ID,concurrentChemo\npt1,1\n")
    model.settings["input"]["predictors_csv"] = str(predictorsCsv)
    _saveSettings(model)
    _model(model)
    assert model.seen["model"]["parameters"]["concurrentChemo"]["val"] == 1.0


def test_fractionationFromPlanCsvPassedToModel(model, tmp_path):
    modelDict = json.loads((model.dir / "model.json").read_text())
    (model.dir / "model.json").write_text(json.dumps(
        {**modelDict, "fractionCorrect": "Yes", "correctionType": "frxSize"}))
    planCsv = tmp_path / "plan.csv"
    planCsv.write_text("ID,Prescribed dose (Gy),Fraction size (Gy)\npt1,70,2\n")
    model.settings["input"]["plan_structures_csv"] = str(planCsv)
    _saveSettings(model)

    resultsDf, errors = _model(model)

    assert errors == []
    assert model.seen["fractionation"] == (2.0, None)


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

    def runFromPredictors(modelFile, predictors, hyperParams=None):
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
    assert _lastTaskLog(predictorsRun.dir)["status"] == logs.STOPPED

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


def test_allExistingNeedsNoSegmentOutput(model):
    model.settings["structures"]["Oral cavity"] = {"source": "existing", "name": "OralCavity"}
    model.settings["input"]["segmentations_dir"] = None
    _saveSettings(model)
    resultsDf, _ = _model(model)

    assert model.calls == []
    assert resultsDf["message"].tolist() == ["Missing structure(s): OralCavity. Available: Parotid_Total."]


# segmentCohort: AI models, then the derived structures, per patient; then the manifest

def _segmentSetup(model, monkeypatch, aiModels=(AI_MODEL,)):
    """The model fixture with 'Parotid AI' (from AI_MODEL's outputs) and AI_MODEL in the settings.
    Stand-ins: the AI model writes pt1_seg.nii.gz; exports are written as files."""
    _useAIRecipe(model)
    model.settings["segment"] = {"ai_models": list(aiModels), "install_dir": "/models"}
    _saveSettings(model)

    def runAIModel(modelNum, record, sessionDir, progressCallback=None, outputDir=None, device=None):
        model.calls.append(("ai", record.pt_id))
        (Path(outputDir) / f"{record.pt_id}_seg.nii.gz").write_bytes(b"mask")

    def importSeg(aiModel, installDir, outputPath, scanNum, planC):
        model.calls.append(("import", outputPath))
        planC.structure.append(_struct("Left parotid"))
        return planC

    def exportStructure(planC, structNum, record, outDir, structName):
        model.calls.append(("export", structName))
        path = Path(outDir) / f"pt1_{structName}_autoseg.nii.gz"
        path.write_bytes(b"mask")
        return str(path)

    monkeypatch.setattr(run, "runAIModel", runAIModel)
    monkeypatch.setattr(run.run_utils, "importSeg", importSeg)
    monkeypatch.setattr(run, "_exportStructure", exportStructure)
    monkeypatch.setattr(run.model_registry, "useInstall", lambda num, name, installDir: None)
    monkeypatch.setattr(run.model_registry, "getWeightsHash", lambda num: "w123")
    monkeypatch.setattr(run.logs, "aiModelProvenance", _provenance)
    monkeypatch.setattr(run.run_utils, "readLabels", lambda outDir, model, installDir: LABELS)


def test_segmentCohortRunsAIModelsThenDerivesAndWritesManifest(model, monkeypatch):
    _segmentSetup(model, monkeypatch)
    results = run.segmentCohort(str(model.dir))

    assert results == {"pt1": None}
    taskLog = _lastTaskLog(model.dir)
    assert taskLog["task"] == "segmentation" and taskLog["status"] == logs.FINISHED
    segDir = f"{taskLog['results_dir']}/segmentations/pt1"
    assert [c[0] for c in model.calls] == ["ai", "import", "derive", "export", "derive", "export"]
    assert model.calls[1] == ("import", str(model.dir.parent / segDir))       # this run's AI outputs
    entry = taskLog["patients"]["pt1"]
    assert entry["derived_files"] == {"Oral cavity": f"{segDir}/pt1_Oral cavity_autoseg.nii.gz",
                                      "Parotid AI": f"{segDir}/pt1_Parotid AI_autoseg.nii.gz"}
    assert entry["ai_models"][AI_MODEL]["files"] == [f"{segDir}/pt1_seg.nii.gz"]
    assert model.seen == {}                                                   # no NTCP

    manifest = run.tracker.readManifest(model.dir.parent)
    assert manifest["structures"] == {"Parotids": {"source": "existing", "name": "Parotid_Total"},
                                      "Oral cavity": {"source": "derive", "method": "built-in"},
                                      "Parotid AI": {"source": "derive", "method": AI_MODEL}}
    assert manifest["patients"]["pt1"] == {"status": "OK", "files": entry["derived_files"]}
    summary = run.tracker.summary(manifest)
    assert (summary.done, summary.total, summary.ready, summary.errors) == (1, 1, 1, 0)


def test_segmentCohortNeedsTheRecipesAIModel(model, monkeypatch):
    _segmentSetup(model, monkeypatch, aiModels=())
    with pytest.raises(ValueError, match=f"Add {AI_MODEL} to segment.ai_models"):
        run.segmentCohort(str(model.dir))


def test_segmentCohortNeedsARecipe(model, monkeypatch):
    _segmentSetup(model, monkeypatch)
    model.settings["structures"]["Parotids"] = {"source": "derive"}
    _saveSettings(model)
    with pytest.raises(ValueError, match="No recipe registered to derive: Parotids"):
        run.segmentCohort(str(model.dir))


def test_segmentCohortSaysWhyStructuresWerentDerived(model, monkeypatch):
    _segmentSetup(model, monkeypatch)

    def failedAIModel(*args, **kwargs):
        raise RuntimeError("GPU out of memory")

    monkeypatch.setattr(run, "runAIModel", failedAIModel)
    errorLog = logs.ErrorLog(model.dir)
    run.segmentCohort(str(model.dir), errorLog)

    assert _errorLines(errorLog) == [
        f"[ERROR] pt1: {AI_MODEL}: GPU out of memory",
        f"[ERROR] pt1: Derive: Oral cavity, Parotid AI not derived because {AI_MODEL} failed for this patient."]


def test_segmentCohortRecordsDeriveErrors(model, monkeypatch):
    _segmentSetup(model, monkeypatch)
    monkeypatch.setattr(run.run_utils, "importSeg", lambda *args: (_ for _ in ()).throw(RuntimeError("bad labels")))
    results = run.segmentCohort(str(model.dir))

    assert results == {"pt1": "Derive: bad labels"}
    summary = run.tracker.summary(run.tracker.readManifest(model.dir.parent))
    assert (summary.done, summary.errors) == (1, 1)


def test_patientMissingFromTheSegmentOutputIsAnError(model):
    _writeSegmentOutput(model.segDir, {})
    resultsDf, errors = _model(model)

    assert resultsDf["status"].tolist() == ["error"]
    assert errors == [f"[ERROR] pt1: NTCP: Required structures missing from segmentations_dir {model.segDir} "
                      f"for this patient: Oral cavity."]
