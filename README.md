# VALIDATE

[![License: GPL v3+](https://img.shields.io/badge/License-GPL_v3%2B-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Docs](https://github.com/aditiiyer/validate/actions/workflows/update_docs.yml/badge.svg)](https://aditiiyer.github.io/validate/)
[![GitHub Stars](https://img.shields.io/github/stars/aditiiyer/validate?style=social)](https://github.com/aditiiyer/validate/stargazers)

Software for the [VALIDATE](https://validate4rt.org) consortium (VALIdation of Decision
support models for rAdioThErapy), to verify published radiotherapy
outcome models on independent patient cohorts.

Validate applies a dosimetric (NTCP) model to a local patient cohort. This includes auto-segmenting
the structures the model needs, computing dose-volume metrics and NTCPs for each patient, and
assessing model discrimination and calibration. Models are shared; patient data stay at your site.

## Core functions

- **Segment:** Runs validated, pre-trained AI models to auto-segment structures of interest. 
Each AI model runs in its own isolated environment via [pyCERR](https://www.github.com/cerr/pycerr.git).
- **Model:** Uses the structures in the data or those a Segment run derived from the AI outputs to compute dose-volume metrics,
including fractionation correction where needed. Computes NTCPs from user-input and/or dynamically computed predictors. 
- **Review:** Visualize model discrimination and calibration (in development).

Supports DICOM, NIfTI/NRRD, or a CSV of pre-computed predictors.

## Install

### Requirements

- Python 3.11.
- [git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).  
  _uv_ installs _Validate_ and selected AI segmentation models along with dependencies.
- Disk space for model weights
- Optional: an NVIDIA GPU (CUDA) or Apple silicon (MPS). Alternatively, segmentation falls back to the
  CPU, which is slower.

### 1. Create an environment

```bash
uv venv --python 3.11        # creates .venv/, downloading Python 3.11 if needed
source .venv/bin/activate    # Windows: .venv\Scripts\activate
```

### 2. Install pyCERR and Validate

```bash
git clone https://github.com/cerr/pyCERR.git
uv pip install -e ./pyCERR
git clone https://github.com/aditiiyer/validate.git
uv pip install -e ./validate
```

Both are editable installs from git checkouts, so the task log can record the exact
validate and pyCERR commits used for each run.

### 3. Verify

```bash
python -c "import cerr, validate; print('ok')"
```

## Run

An analysis is described by a settings file, `<output folder>/analysis/analysis.yaml` (see
[Settings and logs](docs/developer_guide/settings_and_logs.md)). With it in place, run each step from a
script or notebook:

```python
from validate.run import segmentCohort, applyModelToCohort

analysisDir = "/path/to/output_folder/analysis"   # holds analysis.yaml
segmentCohort(analysisDir)         # run the AI models, then derive the structures the model needs
applyModelToCohort(analysisDir)    # compute each patient's NTCP
```

Before `applyModelToCohort`, set `input.segmentations_dir` in `analysis.yaml` to the output folder of the
segmentation run. `segmentCohort` isn't needed if the structures are already in your data, or if you start
from pre-computed predictors.

The notebooks in [tutorials/](tutorials) show complete examples, with sample settings files.

## Outputs

The output folder holds `analysis/` and `results/`. Each run has its own results folder,
`results/<run id>/`, where the run ID is its start time (e.g. `20261216_143002`):

| File | Contents |
|---|---|
| `analysis/analysis.yaml` | Analysis settings (plain YAML). |
| `analysis/segmentation.yaml` | Each patient's structure files, from the last segmentation run. |
| `analysis/task_logs/task_log_<run id>.yaml` | One per run: settings, provenance (the validate, pyCERR and AI model commits, a hash of the weights), hardware and each patient's status. |
| `analysis/task_logs/error_log_<run id>.txt` | Errors and warnings, by patient. |
| `results/<run id>/segmentations/<patient>/` | AI segmentations and derived structures (RTSTRUCT for DICOM input, NIfTI otherwise). |
| `results/<run id>/ntcp.csv` | Each patient's NTCP. |

Metrics are computed with [scikit-learn](https://scikit-learn.org), [statsmodels](https://www.statsmodels.org)
and [scikit-survival](https://scikit-survival.readthedocs.io).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). The release history is in [CHANGELOG.md](CHANGELOG.md).
