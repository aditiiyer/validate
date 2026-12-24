# Settings and logs

Every analysis has the same output folder layout:

```text
<output folder>/
    analysis/
        analysis.yaml                       settings
        task_logs/
            task_log_<run id>.yaml          one per run
            task_log_resume_<run id>.yaml   one per resumed run
            error_log_<run id>.txt          one per run
    results/
        <run id>/                           one folder per run: workbooks, plots, ntcp.csv, segmentations/
```

A run ID is the run's start time, `YYYYMMDD_HHMMSS` (with `_2`, `_3`, ... if two runs start in the
same second).

## analysis.yaml

`core/analysis.py` reads, checks and writes it. `core.analysis.saveSettings` accepts incomplete
settings; a run checks them in full before starting.

```yaml
input:
  start_from: dicom            # dicom | nifti | nrrd | predictors
  data_dir: /data/cohort       # null if start_from: predictors
  predictors_csv: /data/predictors.csv
  plan_structures_csv: null
  segmentations_dir: null      # a Segment output folder, read by the Model step for "derive" and "segmented" structures
compute:
  device: gpu                  # cpu | gpu
model:
  name: Xerostomia (grade 2+)  # pyCERR ROE model name
  file: /path/to/Xerostomia (grade 2+).json   # filled in for built-in models
  hyperparameters: {timeMonths: 24}   # only for models that have them; all of the model's are required
segment:
  ai_models: [CT_HN_SMIT]      # AI models to run (cerr.ai_models names)
  install_dir: /models         # required if ai_models is not empty
structures:
  Oral cavity: {source: derive}
  Esophagus: {source: existing, name: ESOPHAGUS}
```

The valid settings are listed in `core/valid_settings.py`.

### Checking

`core.analysis.checkSettings(settings, complete=True)` reports every problem at once.

- `complete=True` (before a run): every setting the run needs must be filled in.
- `complete=False` (while filling them in): only the values given are checked. `saveSettings` uses this.

### Settings hash

`core.analysis.settingsHash` is the SHA-256 of the settings, in canonical form (formatting, key
order and comments don't count), together with the SHA-256 of each input file they name
(`core.analysis.inputFileHashes`: `input.predictors_csv`, `input.plan_structures_csv`). The contents of data folders and the model
file are not part of it.

## Task logs

Written only by VALIDATE (`logs.TaskLog`), atomically (a temporary file, then a rename). Paths
are relative to the output folder.

```yaml
run_id: 20261216_143205
task: model                    # segment | segmentation | model
status: finished               # running | finished | stopped | failed | crashed
started: '2026-12-16T14:32:05'
ended: '2026-12-16T14:40:11'
resumes_from: null             # file name of the log this run resumes
settings: {...}                # analysis.yaml when the run started
settings_hash: <SHA-256>
input_files: {input.predictors_csv: <SHA-256>}
provenance_id: <SHA-256 of the settings hash and the provenance>
provenance:
  validate_commit: <commit>
  validate_user_modified: false
  pycerr_commit: <commit>
  validate_code_sha256: <SHA-256 of the loaded validate modules' source>
  ai_models: [{number, name, install_dir, repo_commit, weights_sha256, labels, ...}]
hardware: {os, machine, processor, gpus}
error_log: error_log_20261216_143205.txt
results_dir: results/20261216_143205
patients:
  pt_001: {status: OK}         # a segmentation run also lists derived_files
  pt_002: {status: Encountered warning}
  pt_003: {status: Skipping. Encountered error.}
outputs: [results/20261216_143205/ntcp.csv]
```

- **Patient status:** `OK`, `Encountered warning` or `Skipping. Encountered error.` The warnings and
  errors themselves go to the error log only. Patient-level results such as NTCP values are not in
  the task log; they are in `results/<run id>/`.
- **AI model labels** (label number → structure name) are recorded once per AI model, with its
  provenance.
- **Abort:** the patient being processed is not recorded; the error log notes it.
- **Read-only:** the task log is made read-only when the run ends (`finished`, `stopped` or
  `failed`). A run still `running` when a resume is requested is marked `crashed` and made
  read-only.
- **Extra details:** `TaskLog.update` adds top-level sections; `TaskLog.recordPatient`
  takes extra per-patient fields; `TaskLog.addOutputs` lists the files a run wrote. A caller that
  starts the task log and passes it to a pipeline function (`taskLog=`) finishes it itself, so it
  can add its outputs first.

### Resuming

`TaskLog.start(..., resume=True)` continues the last run of the same task:

- that run must not have finished, and its settings hash must match the current one;
- the new log is `task_log_resume_<run id>.yaml`, with `resumes_from` naming the earlier log;
- every patient recorded along the chain is skipped, whatever its status. Failed patients are not
  retried;
- a resumed run can itself be resumed, so the logs form a chain (`TaskLog.chain`,
  `TaskLog.chainPatients`). Results for a resumed run use every patient along the chain; for
  Model runs, `run._chainNtcp` reads each run's `ntcp.csv`.

`logs.resumableRun` returns the last run of a task if it can be resumed with the current settings.

## Error logs

`logs.ErrorLog` writes `task_logs/error_log_<run id>.txt`, one line per error or warning:
`[ERROR] <patient>: <message>` or `[WARNING] <patient>: <message>`. Setup errors (before a run
starts) are written as `(setup)`, and warnings about the whole run as `(run)`.

## ai_model_installs.yaml

`seg/model_registry.py` keeps a record, in the repository folder, of where each AI model is
installed, when, and the SHA-256 of its weights (rehashed only when their size or modified
time changes). The task log copies the hash into each run's provenance.
