"""GUI-specific settings in analysis.yaml.

Lists of valid settings for each GUI. core.analysis checks the settings against these lists.

# Example
    gui: ril
    ril:
      center_id: MSK
      validation_level: L1
      fractionation_correction: "No"
    input:
      start_from: predictors
      predictors_csv: /data/ril.csv
    model:
      name: B1
"""

# Each GUI's section:
#   keys:     keys allowed in the GUI's section
#   required: keys required in the GUI's section
#   inputs:   keys required in the pipeline input section
GUI_KEYS = {
    "ril": {"keys": {"center_id", "validation_level", "fractionation_correction", "alpha_beta_gy",
                     "subpopulation"},
            "required": ("center_id", "validation_level", "fractionation_correction"),
            "inputs": ("predictors_csv",)},
    "xerostomia": {"keys": {"center_id", "validation_level","fractionation_correction", "alpha_beta_gy"},
                   "required": ("center_id", "validation_level", "fractionation_correction"),
                   "inputs": ("data_dir", "predictors_csv")},
    # The shared Segment window (gui/segment.py): its selections are the shared sections only
    "segmentation": {"keys": set(), "required": (), "inputs": ()},
}

# Pipeline section:
PIPELINE_KEYS = {"input", "compute", "model", "segment", "structures"}
TOP_LEVEL_KEYS = PIPELINE_KEYS | {"gui"} | set(GUI_KEYS)
PIPELINE_FILES = ("predictors_csv", "plan_structures_csv") # Input files whose SHA-256 is part of the settings hash
PIPELINE_UNIT_KEYS = {
    "input": {"start_from", "data_dir", "predictors_csv", "plan_structures_csv", "segmentations_dir"},
    "compute": {"device"},
    "model": {"name", "file", "hyperparameters"},
    "segment": {"ai_models", "install_dir"},
}
RAW_DATA_FORMATS = ("dicom", "nifti", "nrrd")
START_FROM_VALUES = RAW_DATA_FORMATS + ("predictors",)
DEVICE_VALUES = ("cpu", "gpu")
STRUCTURE_SOURCES = ("existing", "derive", "segmented")