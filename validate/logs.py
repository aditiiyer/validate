"""Maintain the logs of an analysis, in <output folder>/analysis/task_logs/.

1. Task log: one per run, written only by the tool, made read-only when the run ends (finished,
   stopped or failed), or when a resume finds the run crashed (still "running").
   task_log_<run id>.yaml for a new run; task_log_resume_<run id>.yaml for a run that resumes an
   interrupted one. A resumed run holds only its own patients; earlier ones stay in the log it
   resumes, named by resumes_from, so the logs form a chain::

       run_id: 20261216_143205
       task: model                      # segment | model | derive, or a GUI's own
       status: finished                 # running | finished | stopped | failed | crashed
       started: 2026-12-16T14:32:05
       ended: 2026-12-16T14:40:11
       resumes_from: null               # file name of the log this run resumes
       settings: {...}                  # analysis.yaml when the run started
       settings_hash: <SHA-256>         # core.analysis.settingsHash
       input_files: {<section.key>: <SHA-256>}
       provenance_id: <SHA-256>
       provenance: {...}
       hardware: {...}
       error_log: error_log_<run id>.txt
       results_dir: results/<run id>
       patients:
         pt001: {status: OK, files: [...]}
       outputs: [results/<run id>/...]

   Each patient's status is STATUS_OK, STATUS_WARNING or STATUS_ERROR. The warnings and errors
   themselves are in the error log. A patient interrupted by Abort isn't recorded. A resumed run
   skips every patient recorded in its chain, and runs the rest.

2. Error log: error_log_<run id>.txt, one line per error or warning.

Paths in a task log are relative to the output folder.
"""

import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import warnings
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import yaml

from validate.core import analysis

TASK_LOGS_DIR = "task_logs"
RESULTS_DIR = "results"
TASK_LOG_PREFIX = "task_log_"
RESUME_PREFIX = "task_log_resume_"
ERROR_LOG_PREFIX = "error_log_"
# Single task log of validate 0.7 and earlier; no longer written
TASK_LOG_NAME = "task_log.yaml"

STATUS_OK = "OK"
STATUS_WARNING = "Encountered warning"
STATUS_ERROR = "Skipping. Encountered error."

RUNNING, FINISHED, STOPPED, FAILED, CRASHED = "running", "finished", "stopped", "failed", "crashed"
RUN_END_STATUSES = (FINISHED, STOPPED, FAILED)


def taskLogsDir(analysisDir):
    """<analysisDir>/task_logs/, created if needed.

    Args:
        analysisDir (str or Path): <output folder>/analysis.

    Returns:
        Path: the folder.
    """
    d = Path(analysisDir) / TASK_LOGS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def outputDir(analysisDir):
    """The output folder: the folder holding analysis/ and results/.

    Args:
        analysisDir (str or Path): <output folder>/analysis.

    Returns:
        Path: the folder.
    """
    return Path(analysisDir).resolve().parent


def resultsDir(analysisDir, runId):
    """<output folder>/results/<run id>/.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        runId (str): the run's ID.

    Returns:
        Path: the folder (not created).
    """
    return outputDir(analysisDir) / RESULTS_DIR / runId


def newRunId(analysisDir):
    """A run ID: the start time (YYYYMMDD_HHMMSS), with _2, _3, ... added if a run in
    analysisDir already has that ID.

    Args:
        analysisDir (str or Path): <output folder>/analysis.

    Returns:
        str: the run ID.
    """
    base = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = taskLogsDir(analysisDir)
    runId, n = base, 1
    while any((folder / name).exists() for name in (f"{TASK_LOG_PREFIX}{runId}.yaml",
                                                     f"{RESUME_PREFIX}{runId}.yaml",
                                                     f"{ERROR_LOG_PREFIX}{runId}.txt")):
        n += 1
        runId = f"{base}_{n}"
    return runId


class ErrorLog:
    """A run's error log: one line per error or warning."""

    def __init__(self, analysisDir, runId=None):
        """Open <analysisDir>/task_logs/error_log_<run id>.txt (a new run ID if none is given).

        Args:
            analysisDir (str or Path): <output folder>/analysis.
            runId (str or None): the run's ID.
        """
        self.runId = runId or newRunId(analysisDir)
        self.path = taskLogsDir(analysisDir) / f"{ERROR_LOG_PREFIX}{self.runId}.txt"
        self._file = open(self.path, "a")

    def error(self, patientId, message):
        """Write an error.

        Args:
            patientId (str): the patient's ID, or e.g. "(run)" if it isn't about one patient.
            message (str): the error.
        """
        self._write("ERROR", patientId, message)

    def warning(self, patientId, message):
        """Write a warning.

        Args:
            patientId (str): the patient's ID, or e.g. "(run)" if it isn't about one patient.
            message (str): the warning.
        """
        self._write("WARNING", patientId, message)

    def _write(self, level, patientId, message):
        """Write a message as one line, at once.

        Args:
            level (str): "ERROR" or "WARNING".
            patientId (str): the patient's ID.
            message (str): the message; line breaks become spaces.
        """
        oneLine = " ".join(str(message).split())
        self._file.write(f"[{level}] {patientId}: {oneLine}\n")
        self._file.flush()

    def close(self):
        """Close the file, if it's open."""
        if not self._file.closed:
            self._file.close()


#============================================
# Task log
#============================================
class TaskLog:
    """One run's task log (see the module docstring). Start a run with TaskLog.start.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        path (str or Path): the task log's file.
        data (dict): its contents.
        errorLog (ErrorLog): the run's error log.
    """

    def __init__(self, analysisDir, path, data, errorLog):
        self.analysisDir = str(analysisDir)
        self.path = Path(path)
        self.data = data
        self.errorLog = errorLog

    @classmethod
    def start(cls, analysisDir, task, settings=None, details=None, device="cpu", resume=False, errorLog=None):
        """Check the settings and open a new task log (and error log) for a run.

        Args:
            analysisDir (str): <output folder>/analysis.
            task (str): what runs, e.g. "segment", "model" or a GUI's own task; a resume
                continues the last run of the same task.
            settings (dict or None): the run's settings; None reads analysisDir's analysis.yaml.
            details (dict or None): task-specific provenance added to the software provenance
                (see modelFileProvenance, aiModelProvenance).
            device (str): "cpu" or "gpu"; the GPU used is recorded with the hardware.
            resume (bool): continue the last run of this task, which must not have finished and must
                have the same settings hash. Its patients are skipped (see donePatients).
            errorLog (ErrorLog or None): the error log to use, whose run ID the run takes; None opens
                error_log_<run id>.txt.

        Returns:
            TaskLog

        Raises:
            ValueError: the settings are incomplete or invalid, or the run can't be resumed.
        """
        if settings is None:
            settings = analysis.readSettings(analysisDir)
        analysis.checkSettings(settings)
        currentHash = analysis.settingsHash(settings)

        resumesFrom = None
        if resume:
            previous = lastRun(analysisDir, task)
            if previous is None:
                raise ValueError(f"No earlier {task} run to resume.")
            previousPath, previousLog = previous
            if previousLog["status"] == RUNNING:
                _endCrashedRun(previousPath, previousLog)
            if previousLog["status"] == FINISHED:
                raise ValueError(f"The last {task} run ({previousLog['run_id']}) finished; "
                                 f"there is nothing to resume.")
            if previousLog["settings_hash"] != currentHash:
                raise ValueError(f"The settings or input files changed since run {previousLog['run_id']}; "
                                 f"start a new run instead.")
            resumesFrom = previousPath.name

        runId = errorLog.runId if errorLog is not None else newRunId(analysisDir)
        prefix = RESUME_PREFIX if resume else TASK_LOG_PREFIX
        path = taskLogsDir(analysisDir) / f"{prefix}{runId}.yaml"
        errorLog = errorLog or ErrorLog(analysisDir, runId)
        provenance = {**_provenance(), **(details or {})}
        outDir = outputDir(analysisDir)
        data = {
            "run_id": runId,
            "task": task,
            "status": RUNNING,
            "started": _now(),
            "ended": None,
            "resumes_from": resumesFrom,
            "settings": settings,
            "settings_hash": currentHash,
            "input_files": analysis.inputFileHashes(settings),
            "provenance_id": _sha256(_canonical({"settings_hash": currentHash, **provenance})),
            "provenance": provenance,
            "hardware": _hardware(device),
            "error_log": os.path.relpath(errorLog.path, path.parent),
            "results_dir": os.path.relpath(resultsDir(analysisDir, runId), outDir),
            "patients": {},
            "outputs": [],
        }
        taskLog = cls(analysisDir, path, data, errorLog)
        taskLog._write()
        return taskLog

    @property
    def runId(self):
        """The run's ID."""
        return self.data["run_id"]

    @property
    def resultsDir(self):
        """<output folder>/results/<run id>/ (not created)."""
        return resultsDir(self.analysisDir, self.runId)

    def relativePath(self, path):
        """path relative to the output folder, as task logs record paths.

        Args:
            path (str or Path): the file or folder.

        Returns:
            str: the relative path, with forward slashes.
        """
        return Path(os.path.relpath(Path(path).resolve(), outputDir(self.analysisDir))).as_posix()

    # Recording

    def recordPatient(self, patientId, warningMessages=(), **results):
        """Record a patient that ran: STATUS_OK, or STATUS_WARNING if there were warnings (written to
        the error log). results are added to the patient's entry (e.g. files=[...]).

        Args:
            patientId (str): patient ID.
            warningMessages (iterable of str): the patient's warnings.
            **results: entries to add, as above.
        """
        for message in warningMessages:
            self.errorLog.warning(patientId, message)
        status = STATUS_WARNING if warningMessages else STATUS_OK
        self.data["patients"][patientId] = {"status": status, **results}
        self._write()

    def recordError(self, patientId, messages, warningMessages=(), **results):
        """Record a patient that failed: STATUS_ERROR; the errors (a message or a list) and any
        warnings go to the error log.

        Args:
            patientId (str): patient ID.
            messages (str or list[str]): the errors.
            warningMessages (iterable of str): the patient's warnings.
            **results: entries to add to the patient's entry (e.g. files=[...]).
        """
        for warningMessage in warningMessages:
            self.errorLog.warning(patientId, warningMessage)
        for message in [messages] if isinstance(messages, str) else messages:
            self.errorLog.error(patientId, message)
        self.data["patients"][patientId] = {"status": STATUS_ERROR, **results}
        self._write()

    def recordRunWarnings(self, warningMessages):
        """Write run-level warnings (not about one patient) to the error log.

        Args:
            warningMessages (iterable of str): the warnings.
        """
        for message in warningMessages:
            self.errorLog.warning("(run)", message)

    def addOutputs(self, paths):
        """Add files the run wrote (any path; recorded relative to the output folder).

        Args:
            paths (iterable of str or Path): the files; those already listed aren't added again.
        """
        for path in paths:
            relPath = self.relativePath(path)
            if relPath not in self.data["outputs"]:
                self.data["outputs"].append(relPath)
        self._write()

    def update(self, **sections):
        """Add or replace top-level sections, e.g. a GUI's own run details.

        Args:
            **sections: {section: contents}.

        Raises:
            ValueError: a section is one that only the other TaskLog methods may change.
        """
        reserved = set(sections) & {"run_id", "task", "status", "started", "ended", "resumes_from",
                                    "settings", "settings_hash", "patients", "outputs"}
        if reserved:
            raise ValueError(f"Use the TaskLog methods to change: {', '.join(sorted(reserved))}.")
        self.data.update(sections)
        self._write()

    def finish(self, status=FINISHED):
        """End the run (FINISHED, STOPPED or FAILED), close the error log and make the task log
        read-only.

        Args:
            status (str): how the run ended (one of RUN_END_STATUSES).

        Raises:
            ValueError: status isn't one of RUN_END_STATUSES.
        """
        if status not in RUN_END_STATUSES:
            raise ValueError(f"status must be one of {list(RUN_END_STATUSES)}, got {status!r}.")
        self.data["status"] = status
        self.data["ended"] = _now()
        self._write()
        _makeReadOnly(self.path)
        self.errorLog.close()

    # The chain of resumed runs

    def chain(self):
        """[(path, task log)] from the first run of the chain to this one.

        Returns:
            list of (Path, dict): the runs, oldest first.
        """
        return runChain(self.analysisDir, self.path)

    def chainPatients(self):
        """{patientId: entry} recorded along the chain; a later run's entry replaces an earlier one.

        Returns:
            dict: the patients' entries.
        """
        patients = {}
        for _, log in self.chain():
            patients.update(log.get("patients") or {})
        return patients

    def donePatients(self):
        """Patients recorded along the chain, whatever their status; a resumed run skips them.

        Returns:
            set of str: patient IDs.
        """
        return set(self.chainPatients())

    def _write(self):
        """Write the task log to its file.

        Raises:
            RuntimeError: the run has ended, so the file is read-only.
        """
        if self.data["status"] != RUNNING and self.path.exists() and not os.access(self.path, os.W_OK):
            raise RuntimeError(f"{self.path.name} is closed; run {self.runId} has ended.")
        _writeYaml(self.path, self.data)


def readTaskLog(path):
    """Return the task log at path.

    Args:
        path (str or Path): the task log's file.

    Returns:
        dict: the task log's contents.

    Raises:
        ValueError: it can't be read or isn't a task log.
    """
    path = Path(path)
    try:
        with open(path, "r") as f:
            taskLog = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} can't be read as YAML: {exc}") from None
    if not isinstance(taskLog, dict) or not {"run_id", "task", "status", "patients"} <= taskLog.keys():
        raise ValueError(f"{path} is empty or isn't a validate task log. It may have been edited or "
                         f"damaged; restore it, or move it out of {TASK_LOGS_DIR}/.")
    return taskLog


def taskLogs(analysisDir, task=None):
    """[(path, task log)] in analysisDir's task_logs/, oldest run first; only task's if given.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        task (str or None): the task to list, e.g. "model"; None lists every task's.

    Returns:
        list of (Path, dict): each log's file and contents.
    """
    folder = Path(analysisDir) / TASK_LOGS_DIR
    found = []
    for path in folder.glob(f"{TASK_LOG_PREFIX}*.yaml"):
        log = readTaskLog(path)
        if task is None or log["task"] == task:
            found.append((path, log))
    return sorted(found, key=lambda item: _runIdKey(item[1]["run_id"]))


def lastRun(analysisDir, task):
    """(path, task log) of task's latest run, or None.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        task (str): the task, e.g. "model".

    Returns:
        (Path, dict): the log's file and contents, or None.
    """
    runs = taskLogs(analysisDir, task)
    return runs[-1] if runs else None


def resumableRun(analysisDir, task, settings=None):
    """(path, task log) of task's latest run if it can be resumed with settings (None reads
    analysis.yaml): it didn't finish, and its settings hash matches. Else None.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        task (str): the task, e.g. "model".
        settings (dict or None): the settings to resume with.

    Returns:
        (Path, dict): the log's file and contents, or None.
    """
    previous = lastRun(analysisDir, task)
    if previous is None or previous[1]["status"] == FINISHED:
        return None
    if settings is None:
        settings = analysis.readSettings(analysisDir)
    return previous if previous[1]["settings_hash"] == analysis.settingsHash(settings) else None


def runChain(analysisDir, path):
    """[(path, task log)] from the first run of path's chain (following resumes_from) to path.

    Args:
        analysisDir (str or Path): <output folder>/analysis.
        path (str or Path): the last run's task log.

    Returns:
        list of (Path, dict): each log's file and contents, oldest first.

    Raises:
        ValueError: a log in the chain is missing, or the chain loops.
    """
    folder = Path(analysisDir) / TASK_LOGS_DIR
    chain = []
    seen = set()
    while path is not None:
        path = Path(path)
        if path.name in seen:
            raise ValueError(f"{path.name}'s resumes_from chain loops.")
        seen.add(path.name)
        if not path.exists():
            raise ValueError(f"{path.name}, named in the resumes_from chain, is missing from {folder}.")
        log = readTaskLog(path)
        chain.append((path, log))
        path = folder / log["resumes_from"] if log.get("resumes_from") else None
    return chain[::-1]


def _endCrashedRun(path, taskLog):
    """Mark a run still "running" as crashed and make its log read-only.

    Args:
        path (Path): the task log's file.
        taskLog (dict): its contents; its status is changed in place.
    """
    os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    taskLog["status"] = CRASHED
    _writeYaml(path, taskLog)
    _makeReadOnly(path)


def _makeReadOnly(path):
    """Remove write permission from a file.

    Args:
        path (str or Path): the file.
    """
    mode = os.stat(path).st_mode
    os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def _runIdKey(runId):
    """Sort key for run IDs: start time, then the _2, _3 ... suffix.

    Args:
        runId (str): the run ID.

    Returns:
        tuple: (date, time, suffix number); 1 if there's no suffix.
    """
    parts = str(runId).split("_")
    return (parts[0], parts[1] if len(parts) > 1 else "", int(parts[2]) if len(parts) > 2 else 1)


def _writeYaml(path, data):
    """Write data to path atomically (temporary file, then rename).

    Args:
        path (str or Path): the file; its folder is created if needed.
        data (dict): the contents.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmpPath = path.with_name(path.name + ".tmp")
    with open(tmpPath, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    os.replace(tmpPath, path)


def clearResults(analysisDir, tab):
    """Does nothing: each run has its own task log. Kept until the GUIs no longer call it.

    Args:
        analysisDir (str): not used.
        tab (str): not used.
    """
    return None


@contextmanager
def collectWarnings():
    """Collect the messages of UserWarnings raised inside the block, without
    printing them, so they can be written to the error log.

    Usage::

        with collectWarnings() as messages:
            ...
        # messages now holds the unique warning texts, in order

    Yields:
        list[str]: the messages, filled in when the block ends.
    """
    messages = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield messages
    for w in caught:
        text = str(w.message)
        if issubclass(w.category, UserWarning) and text not in messages:
            messages.append(text)


#============================================
# Provenance
#============================================
def modelFileProvenance(modelFile):
    """Model-tab provenance: the hash of the dosimetric model file.

    Args:
        modelFile (str): the model's parameter file.

    Returns:
        dict: {"model_file_sha256": hex digest}.
    """
    return {"model_file_sha256": _fileSha256(modelFile)}


def aiModelProvenance(aiModel, installDir, weightsSha256=None):
    """Provenance of one AI model install: its number, name, install folder,
    code commit (and whether it has uncommitted changes), and hashes of its
    models.yaml and weights. weightsSha256 comes from the install record, since
    hashing the weights on every run is slow.

    Args:
        aiModel (str or int): the model's name or number (see cerr.ai_models).
        installDir (str): folder AI models are installed in.
        weightsSha256 (str or None): the weights' hash (see seg.model_registry.getWeightsHash).

    Returns:
        dict: the model's provenance entry.
    """
    from cerr.ai_models import install_utils, model_list
    modelNum, _ = model_list.resolveModel(aiModel)
    modelName, repo, _ = install_utils.getModel(aiModel)
    repoPath = install_utils.getRepoPath(repo, installDir)
    modelsYaml = repoPath / "models.yaml"
    return {
        "number": modelNum,
        "name": modelName,
        "install_dir": str(installDir),
        "repo_commit": _git(repoPath, "rev-parse", "HEAD"),
        "repo_user_modified": _userModified(repoPath),
        "models_yaml_sha256": _fileSha256(modelsYaml) if modelsYaml.is_file() else None,
        "weights_sha256": weightsSha256,
    }


def _provenance():
    """Software provenance: validate's and pyCERR's git commits (and whether
    either has uncommitted changes) and the Python version.

    Returns:
        dict: the task log's provenance section.
    """
    import cerr
    validateDir = Path(__file__).resolve().parent
    pycerrDir = Path(cerr.__file__).resolve().parent.parent
    return {
        "validate_commit": _git(validateDir, "rev-parse", "HEAD"),
        "validate_user_modified": _userModified(validateDir),
        "pycerr_commit": _git(pycerrDir, "rev-parse", "HEAD"),
        "pycerr_user_modified": _userModified(pycerrDir),
        "python": platform.python_version(),
        "validate_code_sha256": codeSha256(),
    }


def codeSha256():
    """SHA-256 of the source files of the validate modules loaded in this process.

    Returns:
        str: hex digest of each module's name and file hash, in name order.
    """
    digest = hashlib.sha256()
    for name, module in sorted(sys.modules.copy().items()):
        path = getattr(module, "__file__", None)
        if (name == "validate" or name.startswith("validate.")) and path:
            digest.update(f"{name}\0{_fileSha256(path)}\n".encode("utf-8"))
    return digest.hexdigest()


def _userModified(repoDir):
    """True if repoDir's git checkout has uncommitted changes to tracked files,
    None if it isn't a git checkout.

    Args:
        repoDir (str or Path): the folder.

    Returns:
        bool: whether it has uncommitted changes, or None.
    """
    if _git(repoDir, "rev-parse", "HEAD") is None:
        return None
    return bool(_git(repoDir, "status", "--porcelain", "--untracked-files=no"))


def _fileSha256(path):
    """SHA-256 of a file's contents.

    Args:
        path (str or Path): the file.

    Returns:
        str: hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hardware(device="cpu"):
    """The machine, and the GPU(s) the run uses (see _gpusUsed); device is the
    settings' compute.device, and only Segment runs (AI models) use a GPU.

    Args:
        device (str): "cpu" or "gpu".

    Returns:
        dict: the task log's hardware section.
    """
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "gpus": _gpusUsed(device),
    }


def _gpusUsed(device):
    """The GPU an AI model uses, not every GPU in the machine: none on the CPU; on a
    Mac, its Apple-silicon GPU (MPS); with NVIDIA GPUs, the first one visible to the
    model, i.e. the first in CUDA_VISIBLE_DEVICES if it's set, else GPU 0, numbered
    as nvidia-smi does (runAIModel sets CUDA_DEVICE_ORDER=PCI_BUS_ID to match).

    Args:
        device (str): "cpu" or "gpu".

    Returns:
        list of dict: the GPU's name (with its index and UUID if NVIDIA); empty if none is used.
    """
    if device != "gpu":
        return []
    if sys.platform == "darwin":
        return [{"name": "Apple silicon GPU (MPS)"}] if platform.machine() == "arm64" else []
    listed = _run(["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"])
    if not listed:
        return []
    gpus = []
    for line in listed.splitlines():
        index, uuid, name = (field.strip() for field in line.split(",", 2))
        gpus.append({"index": int(index), "uuid": uuid, "name": name})
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        return []           # no GPU visible to the model
    first = visible.split(",")[0].strip() if visible else "0"
    return [gpu for gpu in gpus if first in (str(gpu["index"]), gpu["uuid"])][:1]


def _git(repoDir, *args):
    """Output of a git command run in a folder.

    Args:
        repoDir (str or Path): the folder.
        *args (str): the git command and its arguments.

    Returns:
        str: the output, or None if the command fails (e.g. not a git checkout).
    """
    return _run(["git", "-C", str(repoDir), *args])


def _run(cmd):
    """Output of cmd, or None if it can't be run or fails.

    Args:
        cmd (list[str]): the command and its arguments.

    Returns:
        str: the output without surrounding whitespace, or None.
    """
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _canonical(obj):
    """An object as JSON text that doesn't depend on key order.

    Args:
        obj: the object.

    Returns:
        str: the text.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _sha256(text):
    """SHA-256 of a text.

    Args:
        text (str): the text.

    Returns:
        str: hex digest.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now():
    """The current local time.

    Returns:
        str: YYYY-MM-DDTHH:MM:SS.
    """
    return datetime.now().isoformat(timespec="seconds")
