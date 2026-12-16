"""Task logs and error logs (logs.py): one task log per run, resume chains, read-only logs, and
provenance."""

import copy
import os
import platform
from pathlib import Path

import pytest
import yaml

from validate import logs
from validate.core import analysis

from conftest import RAW_SETTINGS, writeYaml


def _read(path):
    return yaml.safe_load(Path(path).read_text())


def _errorLines(taskLog):
    taskLog.errorLog.close()
    return Path(taskLog.errorLog.path).read_text().splitlines()


def _settings(**changes):
    settings = copy.deepcopy(RAW_SETTINGS)
    for key, value in changes.items():
        section, name = key.split("__")
        settings[section][name] = value
    return settings


# A new run

def test_newRunWritesTaskLogAndErrorLog(analysisDir):
    taskLog = logs.TaskLog.start(analysisDir, "model")

    runId = taskLog.runId
    assert taskLog.path == analysisDir / "task_logs" / f"task_log_{runId}.yaml"
    assert taskLog.errorLog.path == analysisDir / "task_logs" / f"error_log_{runId}.txt"
    data = _read(taskLog.path)
    assert data["run_id"] == runId
    assert data["task"] == "model"
    assert data["status"] == logs.RUNNING
    assert data["ended"] is None
    assert data["resumes_from"] is None
    assert data["settings"] == RAW_SETTINGS
    assert data["settings_hash"] == analysis.settingsHash(RAW_SETTINGS)
    assert data["error_log"] == f"error_log_{runId}.txt"
    assert data["results_dir"] == f"results/{runId}"
    assert data["patients"] == {} and data["outputs"] == []
    assert taskLog.resultsDir == analysisDir.parent.resolve() / "results" / runId


def test_incompleteSettingsRefused(analysisDir):
    settings = copy.deepcopy(RAW_SETTINGS)
    del settings["model"]
    with pytest.raises(ValueError, match="model is required"):
        logs.TaskLog.start(analysisDir, "model", settings)
    assert not list(analysisDir.glob("task_logs/task_log_*"))


def test_runIdsUnique(analysisDir, monkeypatch):
    class FixedTime:
        @staticmethod
        def now():
            from datetime import datetime
            return datetime(2026, 12, 16, 14, 32, 5)
    monkeypatch.setattr(logs, "datetime", FixedTime)
    first = logs.TaskLog.start(analysisDir, "model")
    second = logs.TaskLog.start(analysisDir, "model")
    assert (first.runId, second.runId) == ("20261216_143205", "20261216_143205_2")


def test_errorLogGivenSetsRunId(analysisDir):
    errorLog = logs.ErrorLog(analysisDir)
    taskLog = logs.TaskLog.start(analysisDir, "model", errorLog=errorLog)
    assert taskLog.runId == errorLog.runId
    assert _read(taskLog.path)["error_log"] == errorLog.path.name


# Patient statuses: details go to the error log only

def test_patientStatuses(analysisDir):
    taskLog = logs.TaskLog.start(analysisDir, "model")
    taskLog.recordPatient("pt1", files=["results/x/pt1.nii.gz"])
    taskLog.recordPatient("pt2", ["Structure 'Parotids' matches 2 structures"])
    taskLog.recordError("pt3", "Missing structure(s): Parotids", ["Low dose"])

    assert _read(taskLog.path)["patients"] == {
        "pt1": {"status": "OK", "files": ["results/x/pt1.nii.gz"]},
        "pt2": {"status": "Encountered warning"},
        "pt3": {"status": "Skipping. Encountered error."},
    }
    assert _errorLines(taskLog) == [
        "[WARNING] pt2: Structure 'Parotids' matches 2 structures",
        "[WARNING] pt3: Low dose",
        "[ERROR] pt3: Missing structure(s): Parotids",
    ]


def test_runWarningsInErrorLogOnly(analysisDir):
    taskLog = logs.TaskLog.start(analysisDir, "model")
    taskLog.recordRunWarnings(["Plan CSV has no row for pt9"])
    assert _errorLines(taskLog) == ["[WARNING] (run): Plan CSV has no row for pt9"]
    assert "warnings" not in _read(taskLog.path)


def test_outputsRelativeToOutputFolder(analysisDir):
    taskLog = logs.TaskLog.start(analysisDir, "model")
    taskLog.addOutputs([taskLog.resultsDir / "ntcp.csv", taskLog.resultsDir / "ntcp.csv"])
    assert _read(taskLog.path)["outputs"] == [f"results/{taskLog.runId}/ntcp.csv"]


def test_updateAddsSectionsButNotReserved(analysisDir):
    taskLog = logs.TaskLog.start(analysisDir, "model")
    taskLog.update(records={"in_file": 10})
    assert _read(taskLog.path)["records"] == {"in_file": 10}
    with pytest.raises(ValueError, match="patients"):
        taskLog.update(patients={})


# Ending a run makes its task log read-only

@pytest.mark.parametrize("status", [logs.FINISHED, logs.STOPPED, logs.FAILED])
def test_endedRunIsReadOnly(analysisDir, status):
    taskLog = logs.TaskLog.start(analysisDir, "model")
    taskLog.finish(status)

    data = _read(taskLog.path)
    assert data["status"] == status and data["ended"] is not None
    assert not os.access(taskLog.path, os.W_OK)
    with pytest.raises(RuntimeError, match="has ended"):
        taskLog.recordPatient("pt1")


# Resuming: same settings hash, a chain of logs, earlier patients skipped

def test_resumeChain(analysisDir):
    first = logs.TaskLog.start(analysisDir, "model")
    first.recordPatient("pt1")
    first.recordError("pt2", "No dose found in plan.")
    first.finish(logs.STOPPED)

    second = logs.TaskLog.start(analysisDir, "model", resume=True)
    assert second.path.name == f"task_log_resume_{second.runId}.yaml"
    assert _read(second.path)["resumes_from"] == first.path.name
    assert second.donePatients() == {"pt1", "pt2"}       # failed patients are skipped too
    second.recordPatient("pt3")
    second.finish(logs.STOPPED)
    assert set(_read(second.path)["patients"]) == {"pt3"}   # earlier patients stay in the earlier log

    third = logs.TaskLog.start(analysisDir, "model", resume=True)
    assert [path.name for path, _ in third.chain()] == [first.path.name, second.path.name, third.path.name]
    assert third.chainPatients() == {"pt1": {"status": "OK"}, "pt2": {"status": "Skipping. Encountered error."},
                                     "pt3": {"status": "OK"}}


def test_resumeContinuesSameTaskOnly(analysisDir):
    model = logs.TaskLog.start(analysisDir, "model")
    model.finish(logs.STOPPED)
    segment = logs.TaskLog.start(analysisDir, "segment")
    segment.finish(logs.FINISHED)

    resumed = logs.TaskLog.start(analysisDir, "model", resume=True)
    assert _read(resumed.path)["resumes_from"] == model.path.name


def test_resumeRefusedWhenSettingsChanged(analysisDir):
    logs.TaskLog.start(analysisDir, "model").finish(logs.STOPPED)
    writeYaml(analysisDir / "analysis.yaml", _settings(compute__device="gpu"))
    with pytest.raises(ValueError, match="settings or input files changed"):
        logs.TaskLog.start(analysisDir, "model", resume=True)


def test_resumeRefusedWhenInputCsvChanged(analysisDir, tmp_path):
    predictorsCsv = tmp_path / "predictors.csv"
    predictorsCsv.write_text("ID,concurrentChemo\npt1,1\n")
    writeYaml(analysisDir / "analysis.yaml", _settings(input__predictors_csv=str(predictorsCsv)))
    logs.TaskLog.start(analysisDir, "model").finish(logs.STOPPED)

    predictorsCsv.write_text("ID,concurrentChemo\npt1,0\n")
    with pytest.raises(ValueError, match="settings or input files changed"):
        logs.TaskLog.start(analysisDir, "model", resume=True)


def test_resumeRefusedAfterFinishedRun(analysisDir):
    logs.TaskLog.start(analysisDir, "model").finish(logs.FINISHED)
    with pytest.raises(ValueError, match="finished; there is nothing to resume"):
        logs.TaskLog.start(analysisDir, "model", resume=True)


def test_resumeWithNoEarlierRun(analysisDir):
    with pytest.raises(ValueError, match="No earlier model run to resume"):
        logs.TaskLog.start(analysisDir, "model", resume=True)


def test_crashedRunEndedAtResume(analysisDir):
    crashed = logs.TaskLog.start(analysisDir, "model")       # never finished
    crashed.recordPatient("pt1")

    resumed = logs.TaskLog.start(analysisDir, "model", resume=True)

    assert _read(crashed.path)["status"] == logs.CRASHED
    assert not os.access(crashed.path, os.W_OK)
    assert resumed.donePatients() == {"pt1"}


def test_resumableRun(analysisDir):
    assert logs.resumableRun(analysisDir, "model") is None
    stopped = logs.TaskLog.start(analysisDir, "model")
    stopped.finish(logs.STOPPED)
    assert logs.resumableRun(analysisDir, "model")[0] == stopped.path
    assert logs.resumableRun(analysisDir, "model", _settings(compute__device="gpu")) is None


# Provenance

def _fakeGit(validateDir):
    """Stand-in for logs._run: git reports commit "v..." and a modified file for
    validate's checkout, commit "p..." and no changes for pyCERR's."""
    def run(cmd):
        isValidate = cmd[2] == str(validateDir)
        return {"rev-parse": ("v" if isValidate else "p") * 40,
                "status": " M run.py" if isValidate else ""}[cmd[3]]
    return run


def test_softwareProvenanceRecordsCommits(analysisDir, monkeypatch):
    monkeypatch.setattr(logs, "_run", _fakeGit(Path(logs.__file__).resolve().parent))

    taskLog = logs.TaskLog.start(analysisDir, "model")

    provenance = _read(taskLog.path)["provenance"]
    assert provenance["validate_commit"] == "v" * 40
    assert provenance["validate_user_modified"] is True
    assert provenance["pycerr_commit"] == "p" * 40
    assert provenance["pycerr_user_modified"] is False
    assert provenance["python"] == platform.python_version()


def test_aiModelProvenance(tmp_path):
    from cerr.ai_models import install_utils
    modelName, repo, _ = install_utils.getModel("CT_HeadAndNeck_OARs")
    repoPath = tmp_path / "models" / repo
    repoPath.mkdir(parents=True)
    (repoPath / "models.yaml").write_text("models: {}\n")

    provenance = logs.aiModelProvenance("CT_HeadAndNeck_OARs", tmp_path / "models", weightsSha256="abc")
    assert provenance["number"] == 3
    assert provenance["name"] == modelName
    assert provenance["install_dir"] == str(tmp_path / "models")
    assert provenance["repo_commit"] is None             # not a git checkout
    assert provenance["repo_user_modified"] is None
    assert provenance["models_yaml_sha256"] == logs._fileSha256(repoPath / "models.yaml")
    assert provenance["weights_sha256"] == "abc"
