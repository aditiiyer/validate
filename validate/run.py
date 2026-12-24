"""Run an analysis on every patient in the cohort.

Segment tab: applyAutoSegToCohort runs the AI models in the settings.
Model tab: applyModelToCohort derives the structures the dosimetric model needs (classic recipes,
and recipes using AI model outputs from input.segmentations_dir), then computes NTCP.
deriveStructuresForCohort only derives them.

Each run has its own task log and error log in <output folder>/analysis/task_logs/ (validate.logs),
and writes its outputs to <output folder>/results/<run id>/:
    AIseg/<patient ID>/   AI model outputs and derived-structure exports
    ntcp.csv              patient_id, ntcp (Model runs)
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

from validate.data_io.read_inputs import (discoverPatients, loadPatientPlanC, getDoseIndex,
                                 loadPatientInfo, getFractionation)
from validate.seg.structures import applyStructureNameMap, getRequiredStructures
from validate.modeling.apply_model import getFractionCorrectionType, getFractionationInputs
from validate.seg import structures, model_registry
from validate.seg.autoseg_pipeline import runAIModel
from validate.data_io.build_capsule import buildCapsule, buildPatientRecord
from validate.core import analysis
from validate import logs

RESULT_COLUMNS = ["patient_id", "ntcp", "status", "message"]
DERIVE_COLUMNS = ["patient_id", "status", "message"]
AUTOSEG_SUFFIX = "_autoseg"
AI_SEG_DIR = "AIseg"
NTCP_FILE_NAME = "ntcp.csv"
ABORTED_MESSAGE = "Aborted by user"
SESSIONS_DIR = "_sessions"


def applyAutoSegToCohort(analysisDir, errorLog=None, progressCallback=None, stageCallback=None,
                         shouldStop=None, isAborted=None, resume=False, taskLog=None):
    """Run the AI models in the settings (segment.ai_models) on every patient in the cohort.

    Each model's outputs are written to results/<run id>/AIseg/<patientId>/ and listed in the task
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

    Returns:
        dict: {patientId: {aiModel: "ok" | "error: <message>"}} for the patients this run processed.
    """
    ownsLog = taskLog is None
    ownsErrorLog = ownsLog and errorLog is None
    errorLog = (errorLog or logs.ErrorLog(analysisDir)) if ownsLog else taskLog.errorLog
    try:
        settings = analysis.readSettings(analysisDir)
        analysis.checkSettings(settings)
        segment = settings.get("segment") or {}
        installDir = segment.get("install_dir")
        device = (settings.get("compute") or {}).get("device", "cpu")
        aiModels = [_getInstalledModelNum(name, installDir) for name in segment.get("ai_models") or []]
        details = {"ai_models": [logs.aiModelProvenance(modelName, installDir,
                                                        model_registry.getWeightsHash(modelNum))
                                 for modelNum, modelName in aiModels]}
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
                patientResult, aborted = _segmentPatient(record, aiModels, installDir, device, analysisDir,
                                                         taskLog, stageCallback, isAborted)
                if aborted:
                    return results, True
                results[patientId] = patientResult
            if progressCallback:
                progressCallback(i + 1, total, patientId)
        return results, False

    return _runAndFinish(run, taskLog, ownsLog)


def _segmentPatient(record, aiModels, installDir, device, analysisDir, taskLog, stageCallback, isAborted):
    """Run each AI model for one patient and record the patient in the task log.

    Returns:
        (dict, bool): {aiModel: "ok" | "error: <message>"}, and True if the run was aborted (the
        patient is then not recorded).
    """
    patientId = record.pt_id
    errorLog = taskLog.errorLog
    outDir = taskLog.resultsDir / AI_SEG_DIR / patientId
    patientResult, modelResults, errors, patientWarnings = {}, {}, [], []
    for modelNum, modelName in aiModels:
        if isAborted and isAborted():
            errorLog.error(patientId, f"{modelName}: {ABORTED_MESSAGE}")
            return patientResult, True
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
                    return patientResult, True
                errors.append(f"{modelName}: {exc}")
                modelResults[modelName] = {}
                patientResult[modelName] = f"error: {exc}"
            finally:
                shutil.rmtree(sessionDir, ignore_errors=True)
        patientWarnings += [f"{modelName}: {message}" for message in modelWarnings]
        modelResults[modelName] = {"status": (logs.STATUS_ERROR if patientResult[modelName] != "ok"
                                              else logs.STATUS_WARNING if modelWarnings else logs.STATUS_OK),
                                   **modelResults[modelName]}
    if errors:
        taskLog.recordError(patientId, errors, patientWarnings, ai_models=modelResults)
    else:
        taskLog.recordPatient(patientId, patientWarnings, ai_models=modelResults)
    return patientResult, False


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


def applyModelToCohort(analysisDir, errorLog=None, progressCallback=None, shouldStop=None, isAborted=None,
                       resume=False, taskLog=None):
    """Apply a dosimetric model to every patient dataset in the cohort.

    For raw data, each patient's structures are taken from the settings file: "existing" ones by
    their name in the data, "derive" ones made with their registered recipe, classic recipes first.
    Recipes that use AI model outputs read them from input.segmentations_dir/<patientId>/
    (e.g. a Segment run's results/<run id>/AIseg/), with pyCERR. Derived structures are
    exported to results/<run id>/AIseg/<patientId>/ for review, then NTCP is computed. NTCPs are
    written to results/<run id>/ntcp.csv; the task log records each patient's status only.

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
    """
    ownsLog = taskLog is None
    ownsErrorLog = ownsLog and errorLog is None
    errorLog = (errorLog or logs.ErrorLog(analysisDir)) if ownsLog else taskLog.errorLog
    try:
        inputs = _modelInputs(os.path.join(analysisDir, analysis.FILE_NAME))
        correctionType = getFractionCorrectionType(inputs.modelFile)
        if ownsLog:
            taskLog = logs.TaskLog.start(analysisDir, "model", details=logs.modelFileProvenance(inputs.modelFile),
                                         resume=resume, errorLog=errorLog)
    except Exception as exc:
        _setupFailed(errorLog, exc, ownsErrorLog)
        raise

    def run():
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
    """Derive one patient's structures and compute NTCP, and record the patient.

    Returns:
        dict: the patient's row (RESULT_COLUMNS), or None if the run was aborted (the patient is
        then not recorded).
    """
    ntcp = None
    derivedFiles = {}   # {structName: exported file}
    outDir = taskLog.resultsDir / AI_SEG_DIR / patientId
    with logs.collectWarnings() as patientWarnings:
        try:
            if inputs.fromPredictors:
                # Values are used as given (dose metrics must already be fractionation-corrected);
                # blank cells are left out, so they're reported as missing predictors
                record = buildPatientRecord(patientId, None, {}, predictorsRow=inputs.predictorsDf.loc[patientId])
                predictors = {name: val for name, val in record.predictors.items() if val is not None}
                ntcp = float(doseModels.runFromPredictors(inputs.modelFile, predictors))
            else:
                patientInfo = _row(inputs.patientInfoDf, patientId)
                record = buildPatientRecord(patientId, dataDir, inputs.recipes, planRow=patientInfo,
                                            predictorsRow=_row(inputs.predictorsDf, patientId))
                planC, doseNum = deriveModelStructures(record, patientInfo, inputs.recipes, inputs.deriveNames,
                                                       outDir, derivedFiles, inputs.segmentationsDir,
                                                       inputs.installDir)
                if doseNum is None:
                    raise ValueError("No dose found in plan.")
                patientModel = applyStructureNameMap(inputs.modelFile, _renamePtStructure(record))
                _setPatientPredictors(patientModel, record.predictors)
                _checkStructuresPresent(planC, getRequiredStructures(patientModel))
                fxSize, fxNum = getFractionation(patientInfo)
                fSizeIn, fNumIn = getFractionationInputs(fxSize, fxNum, correctionType)
                ntcp = float(doseModels.run(patientModel, doseNum, planC, fSizeIn=fSizeIn, fNumIn=fNumIn))
            error = None
        except Exception as exc:
            error = str(exc)
    if error is not None and isAborted and isAborted():
        taskLog.errorLog.error(patientId, f"NTCP: {ABORTED_MESSAGE}")
        return None
    files = {"derived_files": {name: taskLog.relativePath(f) for name, f in derivedFiles.items()}} \
        if derivedFiles else {}
    if error is not None:
        taskLog.recordError(patientId, f"NTCP: {error}", patientWarnings, **files)
        return {"patient_id": patientId, "ntcp": None, "status": "error", "message": error}
    ntcpPath = _appendNtcp(taskLog, patientId, ntcp)
    taskLog.addOutputs([ntcpPath])
    taskLog.recordPatient(patientId, patientWarnings, **files)
    return {"patient_id": patientId, "ntcp": ntcp, "status": "ok", "message": ""}


def deriveStructuresForCohort(analysisDir, errorLog=None, progressCallback=None, shouldStop=None,
                              isAborted=None, resume=False, taskLog=None):
    """Derive the structures set to "derive" in the settings for every patient,
    without computing NTCP (see deriveModelStructures).

    Each patient's exports go to results/<run id>/AIseg/<patientId>/ and are listed in the task log
    (task "derive"), with the patient's status.

    Args:
        analysisDir (str): <output folder>/analysis, holding analysis.yaml.
        errorLog (validate.logs.ErrorLog): optional error log, whose run ID the run takes; None opens
            one. Setup errors (before the run starts, with no task log) are written to it too.
        progressCallback (callable): optional f(done, total, patientId) hook,
            invoked once at the start (0, total, None), then after each patient is processed.
        shouldStop (callable): optional f() -> bool, checked before each patient;
            True stops the run there.
        isAborted (callable): optional f() -> bool; True once the run was aborted. The patient
            being run isn't recorded, and the run stops.
        resume (bool): continue the last derive run (see logs.TaskLog.start).
        taskLog (validate.logs.TaskLog): optional task log started by the caller, who then
            finishes it; errorLog and resume are then ignored.

    Returns:
        pandas.DataFrame: One row per patient this run processed: patient_id, status ("ok" or
        "error"), message.

    Raises:
        ValueError: the settings start from pre-computed predictors, or no structure is set to "derive".
    """
    ownsLog = taskLog is None
    ownsErrorLog = ownsLog and errorLog is None
    errorLog = (errorLog or logs.ErrorLog(analysisDir)) if ownsLog else taskLog.errorLog
    try:
        inputs = _modelInputs(os.path.join(analysisDir, analysis.FILE_NAME))
        if inputs.fromPredictors:
            raise ValueError("Structures can't be derived when starting from pre-computed predictors.")
        if not inputs.deriveNames:
            raise ValueError("No structures are set to Derive.")
        if ownsLog:
            taskLog = logs.TaskLog.start(analysisDir, "derive", details=logs.modelFileProvenance(inputs.modelFile),
                                         resume=resume, errorLog=errorLog)
    except Exception as exc:
        _setupFailed(errorLog, exc, ownsErrorLog)
        raise

    def run():
        rows = []
        done = taskLog.donePatients()
        total = len(inputs.patients)
        if progressCallback:
            progressCallback(0, total, None)
        for i, (patientId, dataDir) in enumerate(inputs.patients):
            if (shouldStop and shouldStop()) or (isAborted and isAborted()):
                return pd.DataFrame(rows, columns=DERIVE_COLUMNS), True
            if patientId not in done:
                derivedFiles = {}
                outDir = taskLog.resultsDir / AI_SEG_DIR / patientId
                with logs.collectWarnings() as patientWarnings:
                    try:
                        patientInfo = _row(inputs.patientInfoDf, patientId)
                        record = buildPatientRecord(patientId, dataDir, inputs.recipes, planRow=patientInfo,
                                                    predictorsRow=_row(inputs.predictorsDf, patientId))
                        deriveModelStructures(record, patientInfo, inputs.recipes, inputs.deriveNames,
                                              outDir, derivedFiles, inputs.segmentationsDir,
                                              inputs.installDir)
                        error = None
                    except Exception as exc:
                        error = str(exc)
                if error is not None and isAborted and isAborted():
                    taskLog.errorLog.error(patientId, f"Derive: {ABORTED_MESSAGE}")
                    return pd.DataFrame(rows, columns=DERIVE_COLUMNS), True
                files = {"derived_files": {name: taskLog.relativePath(f) for name, f in derivedFiles.items()}}
                if error is None:
                    taskLog.recordPatient(patientId, patientWarnings, **files)
                else:
                    taskLog.recordError(patientId, f"Derive: {error}", patientWarnings, **files)
                rows.append({"patient_id": patientId, "status": "ok" if error is None else "error",
                             "message": error or ""})
            if progressCallback:
                progressCallback(i + 1, total, patientId)
        return pd.DataFrame(rows, columns=DERIVE_COLUMNS), False

    return _runAndFinish(run, taskLog, ownsLog)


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


def deriveModelStructures(record, patientInfo, recipes, deriveNames, outDir, derivedFiles=None,
                          segmentationsDir=None, installDir=None):
    """Load one patient's data and derive the model's "derive" structures.

    Validate's own exports are dropped from the loaded data first. Structures are derived on the
    scan the dose is linked to (the first scan if there's no dose), and each is exported to outDir
    (see _deriveStructures). The AI model outputs their recipes use are added first, from
    <segmentationsDir>/<patientId>/.

    Args:
        record: the patient's record (data_io.build_capsule.buildPatientRecord).
        patientInfo (pandas.Series or None): the patient's plan CSV row.
        recipes (dict): {structName: settings entry} for the model's structures.
        deriveNames (list[str]): structures to derive, in order (see _deriveOrder).
        outDir (str or Path): folder for the exports (results/<run id>/AIseg/<patientId>/).
        derivedFiles (dict, optional): filled with {structName: exported file}.
        segmentationsDir (str, optional): folder of AI model outputs, one subfolder per patient.
        installDir (str, optional): AI model install folder, for the outputs' labels when they
            have no labels.json.

    Returns:
        tuple: (planC, doseNum), doseNum None if the patient has no dose.
    """
    planC = loadPatientPlanC(record)
    planC = _dropValidateOutputs(planC)
    doseNum = getDoseIndex(planC, patientId=record.pt_id, patientInfo=patientInfo)
    if deriveNames:
        scanNum = (cerrScan.getScanNumFromUID(planC.dose[doseNum].assocScanUID, planC)
                   if doseNum is not None else 0)
        existingNames = [record.structures[name] for name, recipe in recipes.items()
                         if recipe.get("source") == "existing"]
        planC = _importAIOutputs(planC, scanNum, deriveNames, existingNames, record.pt_id, segmentationsDir,
                                 installDir)
        planC = _deriveStructures(planC, scanNum, deriveNames, existingNames, record, outDir, derivedFiles)
    return planC, doseNum

#===================================
# Helper functions
#====================================
def _modelInputs(settingsPath):
    """Read the Model tab's inputs from the settings: the patients, model file,
    CSV tables and each required structure's recipe."""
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
    segmentationsDir = (analysis.readSettings(os.path.dirname(settingsPath))["input"] or {}).get("segmentations_dir")
    planStructuresCsv = dataCapsule.plan_structures_csv
    requiredStructs = getRequiredStructures(modelFile)
    # Analysis-level recipes for the model's structures ("existing" ones may give a dataset name)
    recipes = {name: dataCapsule.structures.get(name) or {} for name in requiredStructs}
    return SimpleNamespace(
        predictorsDf=predictorsDf, fromPredictors=fromPredictors, patients=patients, modelFile=modelFile,
        patientInfoDf=loadPatientInfo(planStructuresCsv) if planStructuresCsv else None,
        recipes=recipes, segmentationsDir=segmentationsDir, installDir=dataCapsule.ai_install_dir,
        deriveNames=_deriveOrder((name for name in requiredStructs if recipes[name].get("source") == "derive"),
                                 segmentationsDir))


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


def _row(df, ptId):
    """Return dataframe row for a selected patient

    Args:
        df (pandas.DataFrame or None): the data, indexed by patient ID.
        ptId (str): patient ID.

    Returns:
        pandas.Series: the row, or None if there's no data or no row for the patient.
    """
    return df.loc[ptId] if df is not None and ptId in df.index else None


def _deriveOrder(structNames, segmentationsDir=None):
    """structNames in the order they're derived: classic recipes first (they may be
    used by the others), then the rest. Raises if any has no registered recipe, or uses AI model
    outputs and no segmentationsDir is given."""
    structNames = list(structNames)
    missing = [name for name in structNames if structures.getDerivation(name) is None]
    if missing:
        raise ValueError(f"No recipe registered to derive: {', '.join(missing)}. "
                         f"Use an existing structure for these instead.")
    fromAI = [name for name in structNames if structures.getDerivation(name).aiModelName]
    if fromAI and not segmentationsDir:
        raise ValueError(f"Deriving {', '.join(fromAI)} needs AI model outputs; set input.segmentations_dir "
                         f"to their folder (e.g. a Segment run's results/<run id>/AIseg).")
    return sorted(structNames, key=lambda name: structures.getDerivation(name).type != "classic")


def _importAIOutputs(planC, scanNum, deriveNames, existingNames, patientId, segmentationsDir, installDir):
    """Add the outputs of each AI model that deriveNames' recipes use, from
    <segmentationsDir>/<patientId>/, with pyCERR. They are used instead of structures of the same
    name in the patient's data, except the "existing" structures the settings name (existingNames)."""
    aiModels = list(dict.fromkeys(structures.getDerivation(name).aiModelName for name in deriveNames
                                  if structures.getDerivation(name).aiModelName))
    if not aiModels:
        return planC
    patientDir = Path(segmentationsDir) / patientId
    if not patientDir.is_dir():
        raise ValueError(f"No AI model outputs for this patient in {segmentationsDir}.")
    numBefore = len(planC.structure)
    for aiModel in aiModels:
        planC = run_utils.importSeg(aiModel, installDir, str(patientDir), scanNum, planC)
    return _preferStructures(planC, range(numBefore, len(planC.structure)), existingNames)


def _deriveStructures(planC, scanNum, deriveNames, existingNames, record, outDir, derivedFiles=None):
    """Derive deriveNames (in order) for one patient, and export each to outDir for review.

    Derived structures are used instead of structures of the same name in the patient's data,
    except the "existing" structures the settings name (existingNames). Each export is added to
    derivedFiles ({structName: path}) as it's written.
    """
    outDir = Path(outDir)
    derivedNums = []
    for name in deriveNames:
        structNum, planC = structures.getDerivation(name).deriveFn(planC, scanNum)
        outDir.mkdir(parents=True, exist_ok=True)
        exportPath = _exportStructure(planC, structNum, record, outDir, name)
        if derivedFiles is not None:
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
