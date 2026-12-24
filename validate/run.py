"""Run an analysis on every patient in the cohort.

Segment: segmentCohort runs the AI models in the settings, then derives the model's "derive"
         structures from their outputs (or with built-in recipes), per patient, and writes the
         Segment output's manifest (seg.tracker).
         runAISeg runs the AI models only.
Model:   applyModelToCohort evaluates the NTCP from pre-computed predictors, or from each patient's data. Every
         structure the model needs must already be available: in the data, or in a Segment output.

Each run produces a task log and an error log in <output folder>/analysis/task_logs/ (validate.logs),
and writes its outputs to <output folder>/results/<run id>/:
    segmentations/<patient ID>/   AI model outputs and derived-structure exports
                                  (Segment runs)
    ntcp.csv                      patient_id, ntcp (Model runs)
"""

import csv
import os
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from cerr.roe import dosimetric_models as doseModels
from cerr.dcm_export import rtstruct_iod
import cerr.dataclasses.scan as cerrScan
from cerr.dataclasses.structure import getMatchingIndex
from cerr.ai_models import run_utils, model_list
from cerr import plan_container as pc

from validate.data_io.read_inputs import (discoverPatients, loadPatientPlanC, getDoseIndex,
                                 loadPatientInfo, getFractionation)
from validate.seg.structures import applyStructureNameMap, getRequiredStructures
from validate.modeling.apply_model import getFractionCorrectionType, getFractionationInputs, loadModel
from validate.seg import structures, model_registry, tracker
from validate.seg.autoseg_pipeline import runAIModel
from validate.data_io.build_capsule import buildCapsule, buildPatientRecord
from validate.core import analysis
from validate import logs

RESULT_COLUMNS = ["patient_id", "ntcp", "status", "message"]
AUTOSEG_SUFFIX = "_autoseg"
AI_SEG_DIR = "segmentations"
NTCP_FILE_NAME = "ntcp.csv"
ABORTED_MESSAGE = "Aborted by user"
SESSIONS_DIR = "_sessions"
SEGMENT_TASK = tracker.TASK         # segmentCohort's task log task


def runAISeg(analysisDir, errorLog=None, progressCallback=None, stageCallback=None,
             shouldStop=None, isAborted=None, resume=False, taskLog=None, aiModels=None):
    """Run AI models on every patient in the cohort.

    Each model's outputs are written to results/<run id>/segmentations/<patientId>/ and listed in the task
    log, with the patient's status. Each AI model's labels are recorded once, with its provenance.

    Args:
        analysisDir (str): <output folder>/analysis, holding analysis.yaml.
        errorLog (validate.logs.ErrorLog): optional error log, whose run ID the run takes; None opens
            one. Setup errors (before the run starts, with no task log) are written to it too.
        progressCallback (callable): optional f(done, total, patientId) hook,
            invoked once at the start (0, total, None), then after each patient is processed.
        stageCallback (callable): optional f(message) hook for the AI model's stages.
        shouldStop (callable): optional f() -> bool, checked before each patient;
            True stops the run there.
        isAborted (callable): optional f() -> bool; True once the run was aborted (its
            AI model processes killed). The patient being run isn't recorded, and the run stops.
        resume (bool): continue the last Segment run (see logs.TaskLog.start); patients it
            recorded are skipped.
        taskLog (validate.logs.TaskLog): optional task log started by the caller, who then
            finishes it; errorLog and resume are then ignored.
        aiModels (list[str]): optional AI models to run (cerr.ai_models names), used and logged in place
            of the settings' segment.ai_models; None runs those.

    Returns:
        dict: {patientId: {aiModel: "ok" | "error: <message>"}} for the patients this run processed.

    Raises:
        Exception: the run couldn't start (e.g. invalid settings, an AI model that isn't installed, no
            patients), or stopped on an error that isn't one patient's; it's also in the error log.
    """
    ownsLog = taskLog is None
    ownsErrorLog = ownsLog and errorLog is None
    errorLog = (errorLog or logs.ErrorLog(analysisDir)) if ownsLog else taskLog.errorLog
    try:
        settings = analysis.readSettings(analysisDir)
        if aiModels is not None and settings:
            # Part of the logged settings and their hash, so a resume needs the same AI models
            settings["segment"] = {**(settings.get("segment") or {}), "ai_models": list(aiModels)}
        analysis.checkSettings(settings)
        segment = settings.get("segment") or {}
        installDir = segment.get("install_dir")
        device = (settings.get("compute") or {}).get("device", "cpu")
        installedModels = [_getInstalledModelNum(name, installDir) for name in segment.get("ai_models") or []]
        details = {"ai_models": [logs.aiModelProvenance(modelName, installDir,
                                                        model_registry.getWeightsHash(modelNum))
                                 for modelNum, modelName in installedModels]}
        with logs.collectWarnings() as capsuleWarnings:
            dataCapsule = buildCapsule(os.path.join(analysisDir, analysis.FILE_NAME), errorLog=errorLog)
            if not dataCapsule.patients:
                _noPatientsError(dataCapsule.cohort_dir)
        if ownsLog:
            taskLog = logs.TaskLog.start(analysisDir, "segment", settings, details=details, device=device,
                                         resume=resume, errorLog=errorLog)
    except Exception as exc:
        _setupFailed(errorLog, exc, ownsErrorLog)
        raise
    taskLog.recordRunWarnings(capsuleWarnings)

    def run():
        """Run the patients not done yet; return (results, True if stopped early)."""
        results = {}
        done = taskLog.donePatients()
        total = len(dataCapsule.patients)
        if progressCallback:
            progressCallback(0, total, None)
        for i, record in enumerate(dataCapsule.patients.values()):
            if (shouldStop and shouldStop()) or (isAborted and isAborted()):
                return results, True
            patientId = record.pt_id
            if patientId not in done:
                ai = _runAISegOnPt(record, installedModels, installDir, device, analysisDir,
                                   taskLog.resultsDir / AI_SEG_DIR / patientId, taskLog, stageCallback, isAborted)
                if ai.aborted:
                    return results, True
                results[patientId] = ai.patientResult
            if progressCallback:
                progressCallback(i + 1, total, patientId)
        return results, False

    return _runAndFinish(run, taskLog, ownsLog)


def _runAISegOnPt(record, aiModels, installDir, device, analysisDir, outDir, taskLog, stageCallback, isAborted,
                  recordPatient=True):
    """Run each AI model for one patient, writing its outputs to outDir, and (if recordPatient) record
    the patient in the task log.

    Args:
        record (validate.core.data_capsule.PatientRecord): the patient's record.
        aiModels (list of (int, str)): the AI models' numbers and names.
        installDir (str): folder AI models are installed in.
        device (str): "gpu" or "cpu".
        analysisDir (str): <output folder>/analysis; the models' temporary files are kept there while they run.
        outDir (Path): folder for the outputs; created if needed.
        taskLog (validate.logs.TaskLog): the run's task log.
        stageCallback (callable): optional f(message) hook for the AI model's stages.
        isAborted (callable): optional f() -> bool; True once the run was aborted.
        recordPatient (bool): False if the caller records the patient.

    Returns:
        SimpleNamespace: patientResult ({aiModel: "ok" | "error: <message>"}),
                         modelResults (the task log's ai_models entry),
                        errors and warnings (lists of messages), and
                        aborted (True if the run was aborted; written to the error log and the patient isn't recorded).
    """
    patientId = record.pt_id
    errorLog = taskLog.errorLog
    patientResult, modelResults, errors, patientWarnings = {}, {}, [], []

    def result(aborted=False):
        """The patient's results so far."""
        return SimpleNamespace(patientResult=patientResult, modelResults=modelResults, errors=errors,
                               warnings=patientWarnings, aborted=aborted)

    for modelNum, modelName in aiModels:
        if isAborted and isAborted():
            errorLog.error(patientId, f"{modelName}: {ABORTED_MESSAGE}")
            return result(aborted=True)
        sessionDir = Path(analysisDir) / SESSIONS_DIR / patientId / modelName
        with logs.collectWarnings() as modelWarnings:
            try:
                outDir.mkdir(parents=True, exist_ok=True)
                before = _fileStamps(outDir)
                runAIModel(modelNum, record, str(sessionDir), stageCallback, outputDir=str(outDir), device=device)
                # The model's outputs: files it added or rewrote in outDir
                files = sorted(f for f, stamp in _fileStamps(outDir).items() if before.get(f) != stamp)
                if not files:
                    raise RuntimeError(f"{modelName} wrote no output files.")
                _recordLabels(taskLog, modelName, installDir, outDir)
                modelResults[modelName] = {"files": [taskLog.relativePath(outDir / f) for f in files]}
                patientResult[modelName] = "ok"
            except Exception as exc:
                if isAborted and isAborted():
                    errorLog.error(patientId, f"{modelName}: {ABORTED_MESSAGE}")
                    return result(aborted=True)
                errors.append(f"{modelName}: {exc}")
                modelResults[modelName] = {}
                patientResult[modelName] = f"error: {exc}"
            finally:
                shutil.rmtree(sessionDir, ignore_errors=True)
        patientWarnings += [f"{modelName}: {message}" for message in modelWarnings]
        modelResults[modelName] = {"status": (logs.STATUS_ERROR if patientResult[modelName] != "ok"
                                              else logs.STATUS_WARNING if modelWarnings else logs.STATUS_OK),
                                   **modelResults[modelName]}
    if recordPatient:
        if errors:
            taskLog.recordError(patientId, errors, patientWarnings, ai_models=modelResults)
        else:
            taskLog.recordPatient(patientId, patientWarnings, ai_models=modelResults)
    return result()


def _recordLabels(taskLog, modelName, installDir, outDir):
    """Record an AI model's output labels ({file pattern: {label: structure name}}) once per run,
    with its provenance.

    Args:
        taskLog (validate.logs.TaskLog): the run's task log.
        modelName (str): AI model name.
        installDir (str): folder AI models are installed in.
        outDir (Path): folder of the model's outputs.
    """
    entry = next((p for p in taskLog.data["provenance"].get("ai_models") or [] if p["name"] == modelName),
                 None)
    if entry is None or "labels" in entry:
        return
    entry["labels"] = _readLabels(modelName, installDir, outDir)
    taskLog.update(provenance=taskLog.data["provenance"])


def segmentCohort(analysisDir, errorLog=None, progressCallback=None, stageCallback=None, shouldStop=None,
                  isAborted=None, resume=False):
    """Set up every patient's structures for the model: run the AI models in the settings
    (segment.ai_models), then derive the structures set to "derive" from their outputs (or with
    built-in recipes). "existing" structures are left in the data, under their names there.

    Each patient's AI model outputs and derived structures are written to
    results/<run id>/segmentations/<patientId>/ and listed in the task log (task "segmentation"),
    with the patient's status. When the run ends (finished or stopped), the Segment output's
    manifest is written (seg.tracker.writeManifest), which a stage's run reads its structures from.

    Args:
        analysisDir (str): <output folder>/analysis, holding analysis.yaml.
        errorLog (validate.logs.ErrorLog): optional error log, whose run ID the run takes; None opens
            one. Setup errors (before the run starts, with no task log) are written to it too.
        progressCallback (callable): optional f(done, total, patientId) hook,
            invoked once at the start (0, total, None), then after each patient is processed.
        stageCallback (callable): optional f(message) hook for the AI model's stages.
        shouldStop (callable): optional f() -> bool, checked before each patient;
            True stops the run there.
        isAborted (callable): optional f() -> bool; True once the run was aborted (its
            AI model processes killed). The patient being run isn't recorded, and the run stops.
        resume (bool): continue the last segmentation run (see logs.TaskLog.start); patients it
            recorded are skipped.

    Returns:
        dict: {patientId: None if it succeeded, else the error message} for the patients this run
        processed.

    Raises:
        ValueError: nothing to do (no AI models and no structure set to "derive"), or a recipe needs
            an AI model that isn't in segment.ai_models.
    """
    ownsErrorLog = errorLog is None
    errorLog = errorLog or logs.ErrorLog(analysisDir)
    settingsPath = os.path.join(analysisDir, analysis.FILE_NAME)
    try:
        settings = analysis.readSettings(analysisDir)
        analysis.checkSettings(settings)
        segment = settings.get("segment") or {}
        device = (settings.get("compute") or {}).get("device", "cpu")
        inputs = _modelInputs(settingsPath)
        if inputs.fromPredictors:
            raise ValueError("Structures can't be segmented when starting from pre-computed predictors.")
        inputs.deriveNames = _deriveOrder(inputs.deriveNames)
        aiModelNames = segment.get("ai_models") or []
        missing = sorted(set(structures.getRequiredAiModels(inputs.deriveNames)) - set(aiModelNames))
        if missing:
            raise ValueError(f"Add {', '.join(missing)} to segment.ai_models: the derived structures use its outputs.")
        if not aiModelNames and not inputs.deriveNames:
            raise ValueError("Nothing to segment: no AI models and no structure set to derive.")
        aiModels = [_getInstalledModelNum(name, inputs.installDir) for name in aiModelNames]
        details = {"ai_models": [logs.aiModelProvenance(modelName, inputs.installDir,
                                                        model_registry.getWeightsHash(modelNum))
                                 for modelNum, modelName in aiModels],
                   **logs.modelFileProvenance(inputs.modelFile)}
        taskLog = logs.TaskLog.start(analysisDir, SEGMENT_TASK, settings, details=details, device=device,
                                     resume=resume, errorLog=errorLog)
    except Exception as exc:
        _setupFailed(errorLog, exc, ownsErrorLog)
        raise
    # The derived structures use this run's own AI model outputs
    inputs.aiOutputsDir = str(taskLog.resultsDir / AI_SEG_DIR)

    def run():
        """Run the patients not done yet; return (results, True if stopped early)."""
        results = {}
        done = taskLog.donePatients()
        total = len(inputs.patients)
        if progressCallback:
            progressCallback(0, total, None)
        for i, (patientId, dataDir) in enumerate(inputs.patients):
            if (shouldStop and shouldStop()) or (isAborted and isAborted()):
                return results, True
            if patientId not in done:
                error, aborted = _segmentAndDerivePatient(patientId, dataDir, inputs, aiModels, device, analysisDir,
                                                          taskLog, stageCallback, isAborted)
                if aborted:
                    return results, True
                results[patientId] = error
            if progressCallback:
                progressCallback(i + 1, total, patientId)
        return results, False

    results = _runAndFinish(run, taskLog, ownsLog=True)
    tracker.writeManifest(os.path.dirname(os.path.abspath(analysisDir)))
    return results


def _segmentAndDerivePatient(patientId, dataDir, inputs, aiModels, device, analysisDir, taskLog, stageCallback,
                             isAborted):
    """One patient of segmentCohort: the AI models, then the derived structures; record the patient.

    Args:
        patientId (str): patient ID.
        dataDir (str): patient folder.
        inputs (SimpleNamespace): the run's inputs (see _modelInputs), with aiOutputsDir.
        aiModels (list of (int, str)): the AI models' numbers and names.
        device (str): "gpu" or "cpu".
        analysisDir (str): <output folder>/analysis.
        taskLog (validate.logs.TaskLog): the run's task log.
        stageCallback (callable): optional f(message) hook for the AI model's stages.
        isAborted (callable): optional f() -> bool; True once the run was aborted.

    Returns:
        (str or None, bool): the error message (None if it succeeded), and True if the run was aborted
        (the patient is then not recorded).
    """
    outDir = taskLog.resultsDir / AI_SEG_DIR / patientId
    patientInfo = _row(inputs.patientInfoDf, patientId)
    errors, patientWarnings, results = [], [], {}
    with logs.collectWarnings() as recordWarnings:
        try:
            record = buildPatientRecord(patientId, dataDir, inputs.recipes, planRow=patientInfo)
        except Exception as exc:
            record = None
            errors.append(f"Data: {exc}")
    patientWarnings += list(recordWarnings)
    if record is not None and aiModels:
        ai = _runAISegOnPt(record, aiModels, inputs.installDir, device, analysisDir, outDir, taskLog, stageCallback,
                           isAborted, recordPatient=False)
        if ai.aborted:
            return None, True
        errors += ai.errors
        failedModels = [name for name, result in ai.patientResult.items() if result != "ok"]
        if failedModels and inputs.deriveNames:
            errors.append(f"Derive: {', '.join(inputs.deriveNames)} not derived because {', '.join(failedModels)} "
                          f"failed for this patient.")
        patientWarnings += ai.warnings
        results["ai_models"] = ai.modelResults
    if record is not None and not errors and inputs.deriveNames:
        derivedFiles = {}
        with logs.collectWarnings() as deriveWarnings:
            try:
                _deriveModelStructures(record, patientInfo, inputs.recipes, inputs.deriveNames, outDir, derivedFiles,
                                       inputs.aiOutputsDir, inputs.installDir)
                deriveError = None
            except Exception as exc:
                deriveError = str(exc)
        if deriveError is not None and isAborted and isAborted():
            taskLog.errorLog.error(patientId, f"Derive: {ABORTED_MESSAGE}")
            return None, True
        if deriveError is not None:
            errors.append(f"Derive: {deriveError}")
        patientWarnings += list(deriveWarnings)
        results["derived_files"] = {name: taskLog.relativePath(f) for name, f in derivedFiles.items()}
    if errors:
        taskLog.recordError(patientId, errors, patientWarnings, **results)
        return "; ".join(errors), False
    taskLog.recordPatient(patientId, patientWarnings, **results)
    return None, False


def applyModelToCohort(analysisDir, errorLog=None, progressCallback=None, shouldStop=None, isAborted=None,
                       resume=False, taskLog=None):
    """Apply a dosimetric model to every patient dataset in the cohort.

    For raw data, the structures the model needs must already be available: "existing" ones in the
    patient's data, by their name there, and the others ("derive" or "segmented") in the Segment output
    in input.segmentations_dir (made by segmentCohort; see seg.tracker). None are derived here. NTCPs
    are written to results/<run id>/ntcp.csv; the task log records each patient's status only.

    Args:
        analysisDir (str): <output folder>/analysis, holding analysis.yaml, which supplies the
            cohort directory, the dosimetric model, the structures and the CSV inputs.
        errorLog (validate.logs.ErrorLog): optional error log, whose run ID the run takes; None opens
            one. Setup errors (before the run starts, with no task log) are written to it too.
        progressCallback (callable): optional f(done, total, patientId) hook,
            invoked once at the start (0, total, None), then after each patient is processed.
        shouldStop (callable): optional f() -> bool, checked before each patient;
            True stops the run there.
        isAborted (callable): optional f() -> bool; True once the run was aborted. The patient
            being run isn't recorded, and the run stops.
        resume (bool): continue the last Model run (see logs.TaskLog.start); patients recorded
            along its chain are skipped, and their NTCPs read from their runs' ntcp.csv.
        taskLog (validate.logs.TaskLog): optional task log started by the caller, who then
            finishes it; errorLog and resume are then ignored.

    Returns:
        pandas.DataFrame with columns: patient_id, ntcp, status, message, one row per patient
        recorded along the run's chain. status is "ok" or "error"; message holds this run's error
        text (empty for earlier runs').

    Raises:
        ValueError: the settings or CSV inputs are invalid, structures are needed but
            input.segmentations_dir isn't given, or a hyperparameter is missing or not allowed.
    """
    ownsLog = taskLog is None
    ownsErrorLog = ownsLog and errorLog is None
    errorLog = (errorLog or logs.ErrorLog(analysisDir)) if ownsLog else taskLog.errorLog
    try:
        inputs = _modelInputs(os.path.join(analysisDir, analysis.FILE_NAME))
        if inputs.savedNames and not inputs.segmentationsDir:
            raise ValueError(f"Required structures missing from input.segmentations_dir: {', '.join(inputs.savedNames)}.")
        correctionType = getFractionCorrectionType(inputs.modelFile)
        doseModels.checkMissingHyperParams(loadModel(inputs.modelFile), inputs.hyperParams)
        if ownsLog:
            taskLog = logs.TaskLog.start(analysisDir, "model", details=logs.modelFileProvenance(inputs.modelFile),
                                         resume=resume, errorLog=errorLog)
    except Exception as exc:
        _setupFailed(errorLog, exc, ownsErrorLog)
        raise

    def run():
        """Run the patients not done yet; return (the chain's rows, True if stopped early)."""
        rows = {}
        done = taskLog.donePatients()
        total = len(inputs.patients)
        if progressCallback:
            progressCallback(0, total, None)
        stopped = False
        for i, (patientId, dataDir) in enumerate(inputs.patients):
            if (shouldStop and shouldStop()) or (isAborted and isAborted()):
                stopped = True
                break
            if patientId not in done:
                row = _modelPatient(patientId, dataDir, inputs, correctionType, taskLog, isAborted)
                if row is None:
                    stopped = True
                    break
                rows[patientId] = row
            if progressCallback:
                progressCallback(i + 1, total, patientId)
        return _chainNtcpRows(taskLog, rows), stopped

    return _runAndFinish(run, taskLog, ownsLog)


def _modelPatient(patientId, dataDir, inputs, correctionType, taskLog, isAborted):
    """Compute one patient's NTCP, and record the patient.

    Args:
        patientId (str): patient ID.
        dataDir (str or None): patient folder; None when starting from predictors.
        inputs (SimpleNamespace): the run's inputs (see _modelInputs).
        correctionType (str or None): the model's fractionation correction (see getFractionCorrectionType).
        taskLog (validate.logs.TaskLog): the run's task log.
        isAborted (callable): optional f() -> bool; True once the run was aborted.

    Returns:
        dict: the patient's row (RESULT_COLUMNS), or None if the run was aborted (the patient is
        then not recorded).
    """
    ntcp = None
    with logs.collectWarnings() as patientWarnings:
        try:
            if inputs.fromPredictors:
                # Values are used as given (dose metrics must already be fractionation-corrected);
                # blank cells are left out, so they're reported as missing predictors
                predictors = _getPatientPredictors(patientId, inputs.predictorsDf.loc[patientId])
                ntcp = float(doseModels.runFromPredictors(inputs.modelFile, predictors,
                                                          hyperParams=inputs.hyperParams))
            else:
                patientInfo = _row(inputs.patientInfoDf, patientId)
                record = buildPatientRecord(patientId, dataDir, inputs.recipes, planRow=patientInfo,
                                            predictorsRow=_modelPredictorsRow(inputs, patientId))
                savedFiles = (tracker.savedStructureFiles(inputs.segmentationsDir, patientId, inputs.savedNames)
                              if inputs.savedNames else {})
                planC, doseNum = _importModelStructures(record, patientInfo, inputs.recipes, savedFiles)
                if doseNum is None:
                    raise ValueError("No dose found in plan.")
                patientModel = applyStructureNameMap(inputs.modelFile, _renamePtStructure(record))
                _setPatientPredictors(patientModel, record.predictors)
                _checkStructuresPresent(planC, getRequiredStructures(patientModel))
                fxSize, fxNum = getFractionation(patientInfo)
                fSizeIn, fNumIn = getFractionationInputs(fxSize, fxNum, correctionType)
                ntcp = float(doseModels.run(patientModel, doseNum, planC, fSizeIn=fSizeIn, fNumIn=fNumIn,
                                            hyperParams=inputs.hyperParams))
            error = None
        except Exception as exc:
            error = str(exc)
    if error is not None and isAborted and isAborted():
        taskLog.errorLog.error(patientId, f"NTCP: {ABORTED_MESSAGE}")
        return None
    if error is not None:
        taskLog.recordError(patientId, f"NTCP: {error}", patientWarnings)
        return {"patient_id": patientId, "ntcp": None, "status": "error", "message": error}
    ntcpPath = _appendNtcp(taskLog, patientId, ntcp)
    taskLog.addOutputs([ntcpPath])
    taskLog.recordPatient(patientId, patientWarnings)
    return {"patient_id": patientId, "ntcp": ntcp, "status": "ok", "message": ""}


def _getPatientPredictors(patientId, predictorsRow):
    """A patient's pre-computed predictor values, as runFromPredictors takes them.

    Args:
        patientId (str): patient ID.
        predictorsRow (pandas.Series): the patient's row of predictor values, one per column
            (e.g. predictors_csv). Values must already be fractionation-corrected if the model requires it.

    Returns:
        dict: {predictor name: number}. Blank cells are left out, so they're reported as missing
        predictors.
    """
    record = buildPatientRecord(patientId, None, {}, predictorsRow=predictorsRow)
    return {name: value for name, value in record.predictors.items() if value is not None}


def _loadPatientData(record, patientInfo):
    """Load one patient's data, without validate's own exports.

    Args:
        record: the patient's record (data_io.build_capsule.buildPatientRecord).
        patientInfo (pandas.Series or None): the patient's plan CSV row.

    Returns:
        tuple: (planC, doseNum), doseNum None if the patient has no dose.
    """
    planC = _dropValidateOutputs(loadPatientPlanC(record))
    return planC, getDoseIndex(planC, patientId=record.pt_id, patientInfo=patientInfo)


def _doseScanNum(planC, doseNum):
    """The scan the dose is linked to (the first scan if there's no dose).

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        doseNum (int or None): index of the dose.

    Returns:
        int: index into planC.scan.
    """
    return cerrScan.getScanNumFromUID(planC.dose[doseNum].assocScanUID, planC) if doseNum is not None else 0


def _existingNames(record, recipes):
    """The names, in the patient's data, of the structures the settings set to "existing".

    Args:
        record (validate.core.data_capsule.PatientRecord): the patient's record.
        recipes (dict): {structName: settings entry} for the model's structures.

    Returns:
        list[str]: the names.
    """
    return [record.structures[name] for name, recipe in recipes.items() if recipe.get("source") == "existing"]


def _importModelStructures(record, patientInfo, recipes, savedFiles):
    """Load one patient's data and add the structures a Segment run saved for them (Model step).

    Args:
        record, patientInfo: see _loadPatientData.
        recipes (dict): {structName: settings entry} for the model's structures.
        savedFiles (dict): {structName: file} (see seg.tracker.savedStructureFiles); may be empty.

    Returns:
        tuple: (planC, doseNum), doseNum None if the patient has no dose.
    """
    planC, doseNum = _loadPatientData(record, patientInfo)
    if savedFiles:
        planC = _importSavedStructures(planC, _doseScanNum(planC, doseNum), savedFiles,
                                       _existingNames(record, recipes))
    return planC, doseNum


def _deriveModelStructures(record, patientInfo, recipes, deriveNames, outDir, derivedFiles, aiOutputsDir, installDir):
    """Load one patient's data, derive the model's "derive" structures and export each to outDir
    (Segment step; see _deriveStructures). The AI model outputs their recipes use are added first,
    from <aiOutputsDir>/<patientId>/.

    Args:
        record, patientInfo: see _loadPatientData.
        recipes (dict): {structName: settings entry} for the model's structures.
        deriveNames (list[str]): structures to derive, in order (see _deriveOrder).
        outDir (str or Path): folder for the exports (results/<run id>/segmentations/<patientId>/).
        derivedFiles (dict): filled with {structName: exported file}.
        aiOutputsDir (str): folder of the run's AI model outputs, one subfolder per patient.
        installDir (str): AI model install folder, for the outputs' labels when they have no labels.json.
    """
    planC, doseNum = _loadPatientData(record, patientInfo)
    scanNum = _doseScanNum(planC, doseNum)
    existingNames = _existingNames(record, recipes)
    planC = _importAIOutputs(planC, scanNum, deriveNames, existingNames, record.pt_id, aiOutputsDir, installDir)
    _deriveStructures(planC, scanNum, deriveNames, existingNames, record, outDir, derivedFiles)


def _importSavedStructures(planC, scanNum, savedFiles, existingNames):
    """Add structures a Segment run saved ({structName: file}) with pyCERR: an RTSTRUCT (.dcm) or a
    NIfTI mask. They are used instead of structures of the same name in the patient's data, except
    the "existing" structures the settings name (existingNames).

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        scanNum (int): index of the scan NIfTI masks are linked to.
        savedFiles (dict): {structName: file}.
        existingNames (list[str]): names of the structures to keep.

    Returns:
        cerr.plan_container.PlanC: the updated plan container.
    """
    numBefore = len(planC.structure)
    for structName, path in savedFiles.items():
        if str(path).endswith(".dcm"):
            planC = pc.loadDcmDir(str(path), initplanC=planC)
        else:
            planC = pc.loadNiiStructure(str(path), scanNum, planC, labels_dict={structName: 1})
    return _preferStructures(planC, range(numBefore, len(planC.structure)), existingNames)

def _appendNtcp(taskLog, patientId, ntcp):
    """Add a patient's NTCP to results/<run id>/ntcp.csv (patient_id, ntcp); return its path.

    Args:
        taskLog (validate.logs.TaskLog): the run's task log.
        patientId (str): patient ID.
        ntcp (float): the patient's NTCP.

    Returns:
        Path: the file.
    """
    path = taskLog.resultsDir / NTCP_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    isNew = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if isNew:
            writer.writerow(["patient_id", "ntcp"])
        writer.writerow([patientId, repr(ntcp)])
    return path


def _chainNtcp(taskLog):
    """{patientId: NTCP} from the ntcp.csv of every run along taskLog's chain; a later run's value
    replaces an earlier one.

    Args:
        taskLog (validate.logs.TaskLog): the run's task log.

    Returns:
        dict: the NTCPs.
    """
    values = {}
    outDir = logs.outputDir(taskLog.analysisDir)
    for _, log in taskLog.chain():
        path = outDir / log["results_dir"] / NTCP_FILE_NAME
        if path.exists():
            df = pd.read_csv(path, dtype={"patient_id": str})
            values.update(zip(df["patient_id"], df["ntcp"].astype(float)))
    return values


def _chainNtcpRows(taskLog, rows):
    """RESULT_COLUMNS rows for every patient along the chain: this run's rows, and earlier runs'
    patients with their recorded status and NTCP.

    Args:
        taskLog (validate.logs.TaskLog): the run's task log.
        rows (dict): {patientId: row} for the patients this run processed.

    Returns:
        pandas.DataFrame: one row per patient.
    """
    values = _chainNtcp(taskLog)
    allRows = []
    for patientId, entry in taskLog.chainPatients().items():
        if patientId in rows:
            allRows.append(rows[patientId])
        else:
            ok = entry.get("status") != logs.STATUS_ERROR
            allRows.append({"patient_id": patientId, "ntcp": values.get(patientId) if ok else None,
                            "status": "ok" if ok else "error", "message": ""})
    return pd.DataFrame(allRows, columns=RESULT_COLUMNS)


def _setupFailed(errorLog, exc, closeErrorLog):
    """Write a setup error (before the run starts; no task log is written) to the error log.

    Args:
        errorLog (validate.logs.ErrorLog): the run's error log.
        exc (Exception): the error.
        closeErrorLog (bool): True to close the error log (the run opened it).
    """
    errorLog.error("(setup)", str(exc))
    if closeErrorLog:
        errorLog.close()


def _runAndFinish(run, taskLog, ownsLog):
    """Call run() -> (result, stopped). If this function started the task log, end it: finished,
    stopped, or failed (the error written to the error log) if run raises.

    Args:
        run (callable): runs the patients, as above.
        taskLog (validate.logs.TaskLog): the run's task log.
        ownsLog (bool): True if the calling function started the task log.

    Returns:
        run's result.

    Raises:
        Exception: the error run raised.
    """
    try:
        result, stopped = run()
    except Exception as exc:
        taskLog.errorLog.error("(run)", str(exc))
        if ownsLog:
            taskLog.finish(logs.FAILED)
        raise
    if ownsLog:
        taskLog.finish(logs.STOPPED if stopped else logs.FINISHED)
    return result


#===================================
# Helper functions
#====================================
def _noPatientsError(cohortDir):
    """Stop a run that has no patients, before it starts, with the reason: the data
    folder holds no patient folders, or none of them could be read (each is in the
    error log).

    Args:
        cohortDir (str): the data folder.

    Raises:
        ValueError: always.
    """
    if not discoverPatients(cohortDir):
        raise ValueError(f"No patient folders found in {cohortDir}.")
    raise ValueError(f"None of the patient folders in {cohortDir} could be read; see the error log.")


def _fileStamps(folder):
    """Returns file metadata {path relative to folder: (size, modification time)} for every file in the input folder.

    Args:
        folder (str or Path): the folder.

    Returns:
        dict: {relative path: (size in bytes, modification time in ns)}.
    """
    folder = Path(folder)
    return {f.relative_to(folder).as_posix(): (f.stat().st_size, f.stat().st_mtime_ns)
            for f in folder.rglob("*") if f.is_file()}


def _row(df, ptId):
    """Return dataframe row for a selected patient

    Args:
        df (pandas.DataFrame or None): the data, indexed by patient ID.
        ptId (str): patient ID.

    Returns:
        pandas.Series: the row, or None if there's no data or no row for the patient.
    """
    return df.loc[ptId] if df is not None and ptId in df.index else None


def _modelInputs(settingsPath):
    """Gather the inputs to the model, viz. the dataset location, model file, CSV tables and each required structure's recipe.

    Args:
        settingsPath (str): path to analysis.yaml.

    Returns:
        SimpleNamespace: predictorsDf, fromPredictors, patients (list of (patientId, folder)), modelFile,
        predictorNames, patientInfoDf, recipes, installDir, hyperParams, deriveNames, savedNames and
        segmentationsDir.

    Raises:
        ValueError: the settings or CSV inputs are invalid, or there are no patients.
    """
    dataCapsule = analysis.toDataCapsule(settingsPath)
    # Patient-specific clinical factors (selected predictors)
    predictorsDf = loadPatientInfo(dataCapsule.predictors_csv) if dataCapsule.predictors_csv else None
    # Only pre-computed predictors (incl. DVH metrics)?
    fromPredictors = dataCapsule.start_from == "predictors"
    if fromPredictors:
        patients = [(ptId, None) for ptId in sorted(predictorsDf.index)]
    else:
        patients = discoverPatients(dataCapsule.cohort_dir)
        if not patients:
            _noPatientsError(dataCapsule.cohort_dir)
    modelFile = dataCapsule.model["file"]
    inputSettings = analysis.readSettings(os.path.dirname(settingsPath))["input"] or {}
    planStructuresCsv = dataCapsule.plan_structures_csv
    requiredStructs = getRequiredStructures(modelFile)
    # Analysis-level recipes for the model's structures ("existing" ones may give a dataset name)
    recipes = {name: dataCapsule.structures.get(name) or {} for name in requiredStructs}
    return SimpleNamespace(
        predictorsDf=predictorsDf, fromPredictors=fromPredictors, patients=patients, modelFile=modelFile,
        predictorNames=_modelPredictorNames(modelFile),
        patientInfoDf=loadPatientInfo(planStructuresCsv) if planStructuresCsv else None,
        recipes=recipes, installDir=dataCapsule.ai_install_dir,
        hyperParams=dataCapsule.model.get("hyperparameters"),
        # Structures segmentCohort derives
        deriveNames=[name for name in requiredStructs if recipes[name].get("source") == "derive"],
        # Structures applyModelToCohort reads from a Segment output (seg.tracker)
        savedNames=[name for name in requiredStructs if recipes[name].get("source") in ("derive", "segmented")],
        segmentationsDir=inputSettings.get("segmentations_dir"))


def _modelPredictorNames(modelFile):
    """The model's patient-specific (non-dose) predictors: parameters with a "val".

    Args:
        modelFile (str): the model's parameter file.

    Returns:
        list[str]: the predictors' names.
    """
    return [name for name, entry in loadModel(modelFile)["parameters"].items()
            if name != "structures" and isinstance(entry, dict) and "val" in entry]


def _modelPredictorsRow(inputs, patientId):
    """The patient's predictor CSV row, limited to the model's predictors; other columns are ignored.

    Args:
        inputs (SimpleNamespace): the run's inputs (see _modelInputs).
        patientId (str): patient ID.

    Returns:
        pandas.Series: the row, or None if the patient has none.
    """
    row = _row(inputs.predictorsDf, patientId)
    if row is None:
        return None
    return row[[name for name in inputs.predictorNames if name in row.index]]


def _setPatientPredictors(model, predictors):
    """Set patient-specific predictors from CSV row. Blank cells leave the model's value unchanged.

    Args:
        model (dict): model parameters; changed in place.
        predictors (dict): {predictor name: value or None}.

    Returns:
        dict: the model parameters.
    """
    for name, entry in model["parameters"].items():
        if (name != "structures" and isinstance(entry, dict) and "val" in entry
                and predictors.get(name) is not None):
            entry["val"] = predictors[name]
    return model


def _deriveOrder(structNames):
    """structNames in the order they're derived: classic recipes first (they may be
    used by the others), then the rest. Raises if any has no registered recipe.

    Args:
        structNames (list[str]): the structures to derive.

    Returns:
        list[str]: the structures, ordered.

    Raises:
        ValueError: a structure has no registered recipe.
    """
    missing = [name for name in structNames if structures.getDerivation(name) is None]
    if missing:
        raise ValueError(f"No recipe registered to derive: {', '.join(missing)}. "
                         f"Use an existing structure for these instead.")
    return sorted(structNames, key=lambda name: structures.getDerivation(name).type != "classic")


def _getInstalledModelNum(aiModel, installDir):
    """(modelNum, modelName) for an AI model in the settings (given by name or number), after
    checking it is installed in installDir and making that its recorded install.

    Args:
        aiModel (str or int): the AI model's name or number.
        installDir (str): folder AI models are installed in.

    Returns:
        (int, str): the model's number and name.

    Raises:
        RuntimeError: the model isn't installed in installDir.
    """
    modelNum, entry = model_list.resolveModel(aiModel)
    model_registry.useInstall(modelNum, entry["name"], installDir)
    return modelNum, entry["name"]


def _readLabels(modelName, installDir, outDir):
    """The model's output labels ({file pattern: {label: structure name}}), read using
    pyCERR either from labels.json if returned by the model, or from models.yaml. Returns None (with a
    warning) if neither is present.

    Args:
        modelName (str): AI model name.
        installDir (str): folder AI models are installed in.
        outDir (str or Path): folder of the model's outputs.

    Returns:
        dict: the labels, or None.
    """
    try:
        return run_utils.readLabels(str(outDir), modelName, installDir)
    except (OSError, ValueError) as exc:
        warnings.warn(f"Could not read {modelName}'s output labels: {exc}")
        return None


def _importAIOutputs(planC, scanNum, deriveNames,
                     existingNames, patientId, aiOutputsDir,
                     installDir):
    """Import AI models outputs listed in deriveNames' recipes and handle conflicts with existing structures.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        scanNum (int): index of the scan the AI models were run on.
        deriveNames (list[str]): structures to derive.
        existingNames (list[str]): names of the structures to keep (see _preferStructures).
        patientId (str): patient ID.
        aiOutputsDir (str): folder of the run's AI model outputs, one subfolder per patient.
        installDir (str): folder AI models are installed in.

    Returns:
        cerr.plan_container.PlanC: the updated plan container.

    Raises:
        ValueError: the patient has no folder of AI model outputs.
    """
    aiModels = structures.getRequiredAiModels(deriveNames)
    if not aiModels:
        return planC
    patientDir = Path(aiOutputsDir) / patientId
    if not patientDir.is_dir():
        raise ValueError(f"No AI model outputs for this patient in {aiOutputsDir}.")
    numBefore = len(planC.structure)
    for aiModel in aiModels:
        planC = run_utils.importSeg(aiModel, installDir, str(patientDir), scanNum, planC)
    return _preferStructures(planC, range(numBefore, len(planC.structure)), existingNames)


def _deriveStructures(planC, scanNum, deriveNames, existingNames, record,
                      outDir, derivedFiles):
    """Derive deriveNames (in order) for one patient, and export each to outDir for review.

    Derived structures are preferred over structures of the same name in the patient's data,
    except where the user opts to "use existing" structures"  (existingNames).
    Exported structures are recorded to derivedFiles ({structName: path}).

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container, with the AI model outputs.
        scanNum (int): index of the scan.
        deriveNames (list[str]): structures to derive, in order (see _deriveOrder).
        existingNames (list[str]): names of the structures to keep (see _preferStructures).
        record (validate.core.data_capsule.PatientRecord): the patient's record.
        outDir (str or Path): folder for the exports; created if needed.
        derivedFiles (dict): filled with {structName: exported file}.

    Returns:
        cerr.plan_container.PlanC: the updated plan container.
    """
    outDir = Path(outDir)
    derivedNums = []
    for name in deriveNames:
        structNum, planC = structures.getDerivation(name).deriveFn(planC, scanNum)
        outDir.mkdir(parents=True, exist_ok=True)
        exportPath = _exportStructure(planC, structNum, record, outDir, name)
        derivedFiles[name] = exportPath
        derivedNums.append(structNum)
    return _preferStructures(planC, derivedNums, existingNames)


def _preferStructures(planC, preferredNums, keepNames=()):
    """Remove structures sharing a name (case-insensitive) with one of
    preferredNums, so validate's structure is used, with a warning. Structures
    named in keepNames (the settings' "existing" structures) are always kept.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container; changed in place.
        preferredNums (iterable[int]): indices of validate's structures.
        keepNames (iterable of str): names of the structures to keep.

    Returns:
        cerr.plan_container.PlanC: the updated plan container.
    """
    preferredNums = set(preferredNums)
    preferredNames = [planC.structure[i].structureName for i in preferredNums]
    keepNames = {name.lower() for name in keepNames}
    kept = []
    for i, struct in enumerate(planC.structure):
        if (i not in preferredNums and struct.structureName.lower() not in keepNames
                and getMatchingIndex(struct.structureName, preferredNames, "exact")):
            warnings.warn(f"Using validate's '{struct.structureName}' instead of the one in the patient's data.")
        else:
            kept.append(struct)
    planC.structure = kept
    return planC


def _dropValidateOutputs(planC):
    """Remove structures read from validate's own exports (<patientId>_<structName>_autoseg.dcm),
    so they aren't mistaken for the patient's data.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container; changed in place.

    Returns:
        cerr.plan_container.PlanC: the updated plan container.
    """
    def isOutput(struct):
        """True if the structure was read from one of validate's exports."""
        fileName = struct.structureFileName
        return bool(fileName) and Path(fileName).name.endswith(f"{AUTOSEG_SUFFIX}.dcm")

    planC.structure = [s for s in planC.structure if not isOutput(s)]
    return planC


def _renamePtStructure(record):
    """Maps a modeled structure to the corresponding structure name in a given patient dataset (planC).

    DICOM: the record's per-patient names (plan_structures_csv cell, else an "existing" recipe's name).
    NIfTI/NRRD: none, since structures are named to match the model when masks are loaded.

    Args:
        record (validate.core.data_capsule.PatientRecord): the patient's record.

    Returns:
        dict: {modelled structure: name in planC}, for the names that differ.
    """
    if record.file_info.scan_file is not None:
        return {}
    return {model: name for model, name in record.structures.items() if name != model}


def _exportStructure(planC, structNum, record, outDir, structName):
    """Export a derived structure with pyCERR, in the patient's input format:
    RTSTRUCT for DICOM, a NIfTI mask for NIfTI/NRRD (an RTSTRUCT can't be linked
    to a scan loaded from NIfTI). Written as <patientId>_<structName>_autoseg.*

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        structNum (int): index of the structure.
        record (validate.core.data_capsule.PatientRecord): the patient's record.
        outDir (Path): folder to write to.
        structName (str): the structure, as named in the model.

    Returns:
        str: path to the exported file.
    """
    stem = outDir / f"{record.pt_id}_{structName}{AUTOSEG_SUFFIX}"
    if record.file_info.scan_file is None:
        path = str(stem) + ".dcm"
        rtstruct_iod.create([structNum], path, planC,
                            {"seriesDescription": "AI Generated (validate)"})
    else:
        path = str(stem) + ".nii.gz"
        planC.structure[structNum].saveNii(path, planC)
    return path


def _checkStructuresPresent(planC, structNames):
    """Raise error if any required structures are missing before the dosimetric model is applied.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        structNames (list[str]): the structures' names in planC. One that matches several gives a warning.

    Raises:
        ValueError: a structure is missing.
    """
    available = [s.structureName for s in planC.structure]
    missing = [name for name in structNames if not getMatchingIndex(name, available, "exact")]
    if missing:
        raise ValueError(f"Missing structure(s): {', '.join(missing)}. "
                         f"Available: {', '.join(available) if available else 'none'}.")
    for name in structNames:
        matches = getMatchingIndex(name, available, "exact")
        if len(matches) > 1:
            warnings.warn(f"Structure '{name}' matches {len(matches)} structures in the patient's "
                          f"data; the first is used.")
