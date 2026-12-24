# Architecture

VALIDATE is a small set of functions that run one step on every patient of a cohort.
pyCERR does the imaging work: reading DICOM/NIfTI/NRRD, running AI models, structure operations, DVH
metrics and the dosimetric models.

## Modules

The `validate` package is the `validate/` folder in the repository.

| Module | Role |
|---|---|
| `run.py` | The cohort functions: `runAISeg`, `segmentCohort`, `applyModelToCohort`. |
| `core/analysis.py` | Reading, checking and writing `analysis.yaml`. |
| `core/data_capsule.py` | `DataCapsule` (analysis-level settings) and `PatientRecord` (one per patient). |
| `data_io/read_inputs.py` | Finding patients, reading the CSVs, loading a patient's data into pyCERR's `planC`. |
| `data_io/build_capsule.py` | Building the `DataCapsule` and its `PatientRecord`s from the settings and CSVs. |
| `seg/structures.py` | The structures each dosimetric model needs, and the recipes that derive them. |
| `seg/autoseg_pipeline.py` | Installing and running AI models through pyCERR. |
| `seg/model_registry.py` | `ai_model_installs.yaml`: where each AI model is installed, with a hash of its weights. |
| `modeling/apply_model.py` | A dosimetric model's fractionation-correction inputs and hyperparameters, and its predictions. |
| `logs.py` | One task log and error log per run (`TaskLog`, `ErrorLog`), resume chains, and provenance. |

## How a run works

The settings are written to `analysis.yaml`, then a script or notebook calls a function in `run.py`
with the analysis folder.

```{mermaid}
flowchart TD
    U["Script or notebook"] -->|writes| YAML[(analysis.yaml)]
    U -->|calls| R["run.py<br>runAISeg / segmentCohort /<br>applyModelToCohort"]
    YAML --> C["build_capsule<br>DataCapsule + PatientRecords"]
    CSV[(Plan info CSV<br>Predictors CSV)] --> C
    C --> R
    R -->|per patient| P["pyCERR<br>load planC, AI models,<br>derive structures, NTCP"]
    R --> TL[(analysis/task_logs/<br>task log, error log)]
    R --> OUT[(results/run id/)]
```

### Segment: `runAISeg`

For each patient: load the scan, run each AI model in `segment.ai_models` (each in its own
environment, through pyCERR). Outputs go to `results/<run id>/segmentations/<patient ID>/`; the task log
lists them with the patient's status, and records each AI model's labels once. The AI models are
those in `segment.ai_models`, or those passed in (`aiModels`).

### Segment: `segmentCohort`

For each patient: run the AI models as above, then derive the structures set to `derive`, classic
recipes first, from this run's AI outputs. If an AI model fails for a patient, its structures aren't
derived, and the error log says so. Derived structures are exported to
`results/<run id>/segmentations/<patient ID>/`. When the run ends, the Segment output's manifest
(`analysis/segmentation.yaml`, seg.tracker) lists each patient's files.

### Model: `applyModelToCohort`

For each patient:

1. Build the patient's record from the settings, plan info CSV and predictors CSV.
2. Load the patient's data and add the structures set to `derive` or `segmented`, already made by
   a Segment run, from the Segment output in `input.segmentations_dir` (seg.tracker). Nothing is
   derived in this step.
3. Rename the model's structures to the patient's names, set the clinical predictors, and
   compute the NTCP with pyCERR, applying fractionation correction if the model needs it and the
   model's hyperparameters (`model.hyperparameters`, checked by pyCERR before the run).

When starting from pre-computed predictors, steps 2 and 3 are replaced by
`doseModels.runFromPredictors` on the CSV row.

Each NTCP is written to `results/<run id>/ntcp.csv`. Errors are per patient: the patient's status
is recorded in the task log, the error in the error log, and the run moves on.

## Design decisions

**Each AI model runs in its own environment.**
: AI models pin conflicting versions of PyTorch, MONAI and so on. pyCERR installs each one
  into its own virtual environment and runs it as a subprocess, so VALIDATE's environment
  stays small and models can't break each other.

**Settings live in a file.**
: `analysis.yaml` is the single source of truth for a run, so the same analysis can be run
  from a script, shared, or re-opened, and the task log can tie results to the exact
  settings (see {doc}`settings_and_logs`).

**Results are tied to the settings that made them.**
: Each run has its own task log and results folder, with a hash of its settings and input files.
  A run resumes another only if the hashes match.

**Provenance is recorded for every run.**
: The task log records the VALIDATE, pyCERR and AI model commits (and whether they were
  modified), a hash of the AI model weights, and the hardware, so results can be traced and
  compared across sites.
