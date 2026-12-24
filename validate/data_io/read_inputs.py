"""Cohort discovery, importing data and analysis settings to DataCapsule

Inputs::

    Required inputs
     Raw data or pre-computed predictors

        * Raw data
            cohort_dir/
                pt001/   (scan, dose and structure files: DICOM, NIfTI or NRRD)
                pt002/
                ...
        * Predictors (CSV input)
            One row per patient."ID" is required. Other columns are model-dependent.
            Columns containing DVH metrics should be named "<structure> <metric>"  as in the model file (e.g. "Esophagus meanDose").
            Values must already be fractionation-corrected if the model requires correction.

    Optional inputs:

        * plan_structures_csv (optional input alongside raw data)
        One row per patient. Only "ID" is required; every other column is optional.

            ID               Patient folder name under cohort_dir.
            Plan name        DICOM only: RTDOSE file name, used where more than one dose plan is available.
            Prescribed dose (Gy)  Total prescribed dose. Number only, in Gy.
            Fraction size (Gy)    Dose per fraction. Number only, in Gy.
            Fraction number  Number of fractions.
            Scan file        NIfTI/NRRD only: scan file name or wildcard pattern.
            Dose file        NIfTI/NRRD only: dose file name or wildcard pattern.
                             The loaded dose is used as dose index 0.
            <structure>      One column per structure the model requires, named as in
                             the model. The value is:
                             DICOM      : Structure name in the RTSTRUCT
                             NIfTI/NRRD : Mask file name or pattern, or "file:label"
                                       for a label map (e.g. "labels.nii.gz:3")

        File names and patterns are relative to the patient's folder and
        must match exactly one file.

        Example:
        ID,Prescribed dose (Gy),Fraction size (Gy),Fraction number,Scan file,Dose file,Parotids,Oral cavity
        pt_1,70,2,35,scan_*.nii.gz,dose_*.nii.gz,Parotids.nii.gz,labels.nii.gz:3

        * predictors_csv (optional, raw data only)
"""

import os
import glob
import json
import warnings
import pandas as pd
from pydicom.misc import is_dicom

from cerr import plan_container as pc
from cerr.roe import dosimetric_models as doseModels

from validate.core.analysis import FILE_NAME as SETTINGS_FILE_NAME
from validate.logs import RESULTS_DIR, TASK_LOG_NAME, TASK_LOGS_DIR

IMAGE_FILE_EXTENSIONS = (".nii", ".nii.gz", ".nrrd")
# validate's own outputs, which may sit in the cohort folder when it is also the output or analysis
# folder (TASK_LOG_NAME and _autoseg_logs: written by validate 0.7 and earlier)
VALIDATE_OUTPUT_NAMES = {"analysis", RESULTS_DIR, TASK_LOGS_DIR, SETTINGS_FILE_NAME, TASK_LOG_NAME, "_autoseg_logs"}
PLAN_INFO_COLUMNS = ["ID", "Plan name", "Prescribed dose (Gy)",
                     "Fraction size (Gy)", "Fraction number"]


def discoverPatients(cohortDir):
    """List patient subdirectories of a cohort directory.

    Args:
        cohortDir (str): Path to the parent directory holding DICOM/ NIfTI/NRRD data.

    Returns:
        list of (patientId, dicomDir) tuples, sorted by patientId. validate's
        own outputs (VALIDATE_OUTPUT_NAMES: the analysis, results and log folders,
        settings file and task log) are skipped, since the cohort folder may
        also be the output or analysis folder, and so are analysis folders inside the cohort folder
        (subfolders holding a settings file).
    """
    entries = []
    for name in sorted(os.listdir(cohortDir)):
        if name in VALIDATE_OUTPUT_NAMES:
            continue
        path = os.path.join(cohortDir, name)
        if os.path.isdir(path) and not os.path.exists(os.path.join(path, SETTINGS_FILE_NAME)):
            entries.append((name, path))
    return entries


def inferFileFormat(dataDir):
    """Return data format.
    Identifies raw data format (dicom) or (nifti_nrrd).

    Args:
        dataDir (str): patient folder.

    Returns:
        str: "dicom" or "nifti_nrrd".

    Raises:
        ValueError: the folder holds both kinds of file, or neither.
    """
    fileNames = [f for f in os.listdir(dataDir) if os.path.isfile(os.path.join(dataDir, f))]
    hasImageFiles = any(f.lower().endswith(IMAGE_FILE_EXTENSIONS) for f in fileNames)
    hasDicomFiles = any(is_dicom(os.path.join(dataDir, f)) for f in fileNames
                        if not f.lower().endswith(IMAGE_FILE_EXTENSIONS))
    if hasImageFiles and hasDicomFiles:
        raise ValueError(f"{dataDir} holds both DICOM and NIfTI/NRRD files.")
    if hasImageFiles:
        return "nifti_nrrd"
    if hasDicomFiles:
        return "dicom"
    raise ValueError(f"No DICOM, NIfTI or NRRD files found in {dataDir}.")


def loadPatientPlanC(record):
    """Load a single patient's planC from a DICOM, NIfTI or NRRD folder.

    Args:
        record (validate.core.data_capsule.PatientRecord): The patient directory is
            in record.file_info.data_dir (DICOM). For NIfTI/NRRD,
            record.file_info.scan_file (required) and dose_file (optional)
            name the scan and dose, and record.file_info.structure_files maps
            each modelled structure to its mask file, or "file:label" for a
            label map (default: binary mask, label 1); all relative to that folder.
            Each mask is named after its modelled structure in planC.

    Returns:
        cerr.plan_container.PlanC

    Raises:
        ValueError: the folder's format can't be determined, or no scan file is given for NIfTI/NRRD.
    """
    dataDir = record.file_info.data_dir
    fileFormat = inferFileFormat(dataDir)
    if fileFormat == "dicom":
        return pc.loadDcmDir(dataDir)
    if fileFormat != "nifti_nrrd":
        raise ValueError(f"Unsupported file format: {fileFormat!r}")

    if record.file_info.scan_file is None:
        raise ValueError(f"No 'Scan file' given for patient {record.pt_id!r} in plan_structures_csv.")
    planC = pc.loadNiiScan(os.path.join(dataDir, record.file_info.scan_file))

    if record.file_info.dose_file is not None:
        planC = pc.loadNiiDose(os.path.join(dataDir, record.file_info.dose_file), 0, planC)

    # Group structures by file so a label map shared by several structures is read once
    multiLabelFile = {}
    for structName, fileAndLabel in record.file_info.structure_files.items():
        maskFile, _, label = fileAndLabel.partition(":")
        structFile = os.path.join(dataDir, maskFile)
        multiLabelFile.setdefault(structFile, {})[structName] = int(label) if label else 1
    for structFile, labelsDict in multiLabelFile.items():
        planC = pc.loadNiiStructure(structFile, 0, planC, labelsDict)

    return planC



def loadPatientInfo(csvPath, idColumn="ID", raiseErrors=True):
    """Read a CSV of patient information (e.g. plan_structures_csv, predictors_csv)
    indexed by patient ID, and check the IDs: the ID column is present, with no duplicates or blanks.

    All columns besides "ID" are optional and only consulted when needed:

    In plan_structures_csv::

        "Plan name"       - RTDOSE file name, to disambiguate patients with
                              more than one dose (see getDoseIndex).
        "Prescribed dose (Gy)" - total prescribed dose (Gy).
        "Fraction size (Gy)"   - dose per fraction (Gy).
        "Fraction number"  - number of fractions.
        Supplying any two of the last three lets the third be derived (see
        getFractionation).

    In predictors_csv::

        "<structure> <metric>" - start_from: predictors only. One column per
                              dose metric the model uses, named as in the
                              model file (e.g. "Esophagus meanDose").
                              Values must already be fractionation-corrected
                              if the model requires correction.
        "<predictor>"     - one column per non-dose predictor the model lists,
                              named as in the model file (e.g. "gender",
                              "concurrentChemo"). Values are the numeric codes
                              from the model's "desc" (e.g. Female = 1);
                              Yes/No (any case) are read as 1/0.
        With raw data, only non-dose predictors are read from this file; dose
        metrics are computed from the images.

    Args:
        csvPath (str): path to the CSV. Values are read as text.
        idColumn (str): the patient ID column, e.g. "ID" (matching the DICOM
            subdirectory names).
        raiseErrors (bool): True: raise one ValueError listing every ID problem.
            False: return the problems with the data.

    Returns:
        pandas.DataFrame indexed by idColumn (not indexed if the column is missing);
        with raiseErrors=False, (DataFrame, list of str: the ID problems, empty if none).

    Raises:
        ValueError: the IDs have problems, and raiseErrors is True.
    """
    df = pd.read_csv(csvPath, dtype=str)
    df.columns = df.columns.str.strip()
    problems = []
    if idColumn not in df.columns:
        problems.append(f"CSV must have an '{idColumn}' column; found columns: {list(df.columns)}")
    else:
        ids = df[idColumn].dropna()
        duplicateIds = sorted(ids[ids.duplicated()].unique())
        if duplicateIds:
            problems.append(f"{csvPath} has duplicate IDs: {duplicateIds}")
        blanks = int(df[idColumn].isna().sum())
        if blanks:
            problems.append(f"{csvPath} has {blanks} blank ID(s)")
        df = df.set_index(idColumn)
    if not raiseErrors:
        return df, problems
    if problems:
        raise ValueError("\n".join(problems))
    return df


def getDoseIndex(planC, patientId=None, patientInfo=None):
    """Return the index of the dose to use for this patient.

    If planC has no dose, None is returned. If it has exactly one dose, that
    dose is used. Otherwise patientInfo (a row of loadPatientInfo's result)
    must supply a "Plan name" value (RTDOSE file name), matched against each
    dose's doseFileName.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        patientId (str): DICOM subdirectory name, used in error messages.
        patientInfo (pandas.Series or None): this patient's row from
            loadPatientInfo, required when planC has more than one dose.

    Returns:
        int: index into planC.dose, or None if there is no dose.

    Raises:
        ValueError: planC has more than one dose, and "Plan name" is missing or doesn't match exactly one.
    """
    numDoses = len(planC.dose)
    if numDoses == 0:
        return None
    if numDoses == 1:
        return 0

    dosePlanName = patientInfo.get("Plan name") if patientInfo is not None else None
    if dosePlanName is None or pd.isna(dosePlanName) or not str(dosePlanName).strip():
        raise ValueError(
            f"Found {numDoses} doses; provide a 'Plan name' entry for patient "
            f"{patientId!r} in the CSV to select which one to use.")

    dosePlanName = os.path.basename(str(dosePlanName))
    fileNames = [os.path.basename(str(d.doseFileName)) for d in planC.dose]
    matchIdxV = [i for i, fname in enumerate(fileNames) if fname == dosePlanName]

    if not matchIdxV:
        raise ValueError(
            f"Dose plan {dosePlanName!r} for patient {patientId!r} does not "
            f"match any of the {numDoses} dose files found: {fileNames}")
    if len(matchIdxV) > 1:
        raise ValueError(
            f"Dose plan {dosePlanName!r} for patient {patientId!r} matches "
            f"multiple doses: {[fileNames[i] for i in matchIdxV]}")
    return matchIdxV[0]


def getFractionation(patientInfo):
    """Return this patient's (fxSize, fxNum) from plan_structures_csv.

    A missing value is derived from "Prescribed dose (Gy)" and either fraction size or number.
    Either value is None if it can't be resolved.

    Args:
        patientInfo (pandas.Series or None): this patient's row from
            loadPatientInfo. None if no plan_structures_csv was given, or
            this patient has no row in it.

    Returns:
        tuple: (fxSize, fxNum), each a float or None.
    """
    return _csvFrxSize(patientInfo), _csvFrxNum(patientInfo)

#============================================
# Helper functions to read CSVs
#============================================
def _resolveFile(dataDir, pattern, column):
    """Return the file in dataDir matching pattern (name or wildcard).

    Args:
        dataDir (str): patient folder.
        pattern (str or None): file name or wildcard.
        column (str): the CSV column the pattern is from, named in error messages.

    Returns:
        str: the file's path.

    Raises:
        ValueError: no pattern is given, or it doesn't match exactly one file.
    """
    if pattern is None:
        raise ValueError(f"No '{column}' given for this patient in plan_structures_csv.")
    matches = sorted(glob.glob(os.path.join(dataDir, pattern)))
    if len(matches) != 1:
        raise ValueError(
            f"'{column}' pattern {pattern!r} matched {len(matches)} files in "
            f"{dataDir} (expected exactly one): {matches}")
    return matches[0]


def _textField(patientInfo, column):
    """A CSV cell as text.

    Args:
        patientInfo (pandas.Series or None): the patient's row.
        column (str): the cell's column.

    Returns:
        str: the text without surrounding spaces, or None if the row, column or value is missing.
    """
    if patientInfo is None or column not in patientInfo:
        return None
    value = patientInfo[column]
    if value is None or pd.isna(value) or not str(value).strip():
        return None
    return str(value).strip()


YES_NO_CODES = {"yes": 1.0, "no": 0.0}


def _predictorField(predictorsRow, column):
    """A predictor cell as a number: Yes/No (any case) -> 1/0, else as _numericField.

    Args:
        predictorsRow (pandas.Series or None): the patient's row from predictors_csv.
        column (str): the cell's column.

    Returns:
        float: the number, or None if the row, column or value is missing.
    """
    if predictorsRow is not None and column in predictorsRow:
        code = YES_NO_CODES.get(str(predictorsRow[column]).strip().lower())
        if code is not None:
            return code
    return _numericField(predictorsRow, column)


def _numericField(patientInfo, column):
    """A CSV cell as a number.

    Args:
        patientInfo (pandas.Series or None): the patient's row.
        column (str): the cell's column.

    Returns:
        float: the number, or None if the row, column or value is missing.

    Raises:
        ValueError: the value isn't a number.
    """
    if patientInfo is None or column not in patientInfo:
        return None
    value = patientInfo[column]
    if value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip():
        return None
    try:
        return float(value)
    except ValueError:
        raise ValueError(
            f"{patientInfo.name}: '{column}' must be a number, got {value!r}") from None


def _csvFrxSize(patientInfo):
    """Dose per fraction (Gy), as given or derived from the prescribed dose and number of fractions.

    Args:
        patientInfo (pandas.Series or None): the patient's row from plan_structures_csv.

    Returns:
        float: the fraction size, or None if it can't be resolved.
    """
    frxSize = _numericField(patientInfo, "Fraction size (Gy)")
    if frxSize is not None:
        return frxSize
    rx = _numericField(patientInfo, "Prescribed dose (Gy)")
    frxNum = _numericField(patientInfo, "Fraction number")
    return rx / frxNum if rx is not None and frxNum else None


def _csvFrxNum(patientInfo):
    """Number of fractions, as given or derived from the prescribed dose and fraction size (with a warning
    if the result isn't a whole number).

    Args:
        patientInfo (pandas.Series or None): the patient's row from plan_structures_csv.

    Returns:
        float: the number of fractions, or None if it can't be resolved.
    """
    frxNum = _numericField(patientInfo, "Fraction number")
    if frxNum is not None:
        return frxNum
    rx = _numericField(patientInfo, "Prescribed dose (Gy)")
    frxSize = _numericField(patientInfo, "Fraction size (Gy)")
    if rx is None or not frxSize:
        return None
    frxNum = rx / frxSize
    if abs(frxNum - round(frxNum)) > 1e-6:
        warnings.warn(f"{patientInfo.name}: fraction number derived from 'Prescribed dose (Gy)' "
                      f"/ 'Fraction size (Gy)' = {rx:g} / {frxSize:g} = {frxNum:.3f} is not a whole number.")
    return frxNum

