"""Apply a cerr.roe dosimetric model to a single patient dataset/pre-computed predictors.
"""

import copy
import json

import numpy as np
from cerr.roe import dosimetric_models as doseModels


def loadModel(modelFile):
    """A model's parameters, returned as a dictionary.

    Args:
        modelFile (str or dict): built-in model name, path to a model parameter JSON file, or
            the parameters (returned as a copy).

    Returns:
        dict: the model parameters.
    """
    if isinstance(modelFile, dict):
        return copy.deepcopy(modelFile)
    if ".json" not in modelFile:
        modelFile = doseModels.mapModelToFile(modelFile)
    with open(modelFile, "r") as f:
        return json.load(f)


def predictorNames(model, settings=()):
    """List predictors in a specified model: "<structure> <metric>" for dose metrics, the
    parameter name otherwise (compatible with pyCERR's runFromPredictors).

    Args:
        model (dict): model parameters.
        settings (iterable of str): names of run-wide settings (e.g. "timeMonths"); left out.

    Returns:
        list[str]: the names.
    """
    params = model["parameters"]
    names = [f"{struct} {metric}" for struct, metrics in params.get("structures", {}).items()
             for metric in metrics]
    names += [name for name, entry in params.items()
              if name not in ("structures", "baselineHazard") and name not in settings
              and isinstance(entry, dict) and "val" in entry and entry["val"] is None]
    return names


def listHyperParams(modelFile):
    """A model's hyperparameters that apply to a whole run (cohort).

    Args:
        modelFile (str or dict): as for loadModel.

    Returns:
        dict: {name: {"val": the model file's value, None if the user must choose,
        "options": {label: allowed value}, empty if any value is allowed}}.
    """
    return {name: {"val": entry.get("val"), "options": dict(entry.get("desc") or {})}
            for name, entry in (loadModel(modelFile).get("hyperParameters") or {}).items()}


def predictedRisks(model, patientPredictors, hyperParams=None):
    """Batch pyCERR's runFromPredictors across a cohort. Returned value depends on outputType setting.

    Args:
        model (dict): model parameters.
        patientPredictors (list of dict): {predictor name: value} per patient (see
            validate.run._getPatientPredictors).
        hyperParams (dict): {name: value} for the model's hyperparameters, e.g.
            {"timeMonths": 24, "outputType": "survival"}.

    Returns:
        numpy.ndarray: one prediction per patient.
    """
    return np.array([float(doseModels.runFromPredictors(model, predictors, hyperParams=hyperParams))
                     for predictors in patientPredictors])


def baselineHazard(model, timeMonths):
    """A Cox model's baseline cumulative hazard at timeMonths, from the model file's valByTime.

    Args:
        model (dict): model parameters.
        timeMonths (int): follow-up time in months.

    Returns:
        float: the hazard, or None.
    """
    for time, hazard in model["parameters"]["baselineHazard"].get("valByTime", {}).items():
        if float(time) == timeMonths and hazard is not None:
            return float(hazard)
    return None


def getFractionCorrectionType(modelFile):
    """Return the fractionation-correction method a model requires.

    Args:
        modelFile (str): built-in model name or path to a model parameter
            JSON file (same accepted forms as dosimetric_models.run).

    Returns:
        "frxSize", "frxNum", or None if the model needs no correction.

    Raises:
        ValueError: the model requires correction, but its correctionType isn't recognized.
    """
    model = loadModel(modelFile)

    if model.get("fractionCorrect", "No").strip().lower() != "yes":
        return None

    correctionType = model.get("correctionType", "").strip().lower()
    if correctionType == "frxsize":
        return "frxSize"
    if correctionType == "frxnum":
        return "frxNum"
    raise ValueError(
        f"Model requires fractionation correction but has an unrecognized "
        f"correctionType: {model.get('correctionType')!r}")


def getFractionationInputs(fxSize, fxNum, correctionType):
    """Return the fraction size or number of the modelled dataset where fractionation correction is required.

    Args:
        fxSize (float or None): fraction size, from data_io.read_inputs.getFractionation.
        fxNum (float or None): fraction number, from data_io.read_inputs.getFractionation.
        correctionType: result of getFractionCorrectionType() for the model
            being applied.

    Returns:
        (fSizeIn, fNumIn) tuple; the entry not required by correctionType is
        None. Both are None when correctionType is None.

    Raises:
        ValueError: the value the correction needs is missing, or correctionType isn't recognized.
    """
    if correctionType is None:
        return None, None

    if correctionType == "frxSize":
        if fxSize is None:
            raise ValueError(
                "Model requires fraction-size correction; provide 'Fraction "
                "size (Gy)' (or both 'Prescribed dose (Gy)' and 'Fraction "
                "number') for this patient in plan_structures_csv.")
        return fxSize, None

    if correctionType == "frxNum":
        if fxNum is None:
            raise ValueError(
                "Model requires fraction-number correction; provide "
                "'Fraction number' (or both 'Prescribed dose (Gy)' and "
                "'Fraction size (Gy)') for this patient in plan_structures_csv.")
        return None, fxNum

    raise ValueError(f"Unknown correctionType: {correctionType!r}")
