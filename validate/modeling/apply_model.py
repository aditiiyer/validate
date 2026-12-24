"""Apply a cerr.roe dosimetric model to a single patient dataset/pre-computed predictors.
"""

import json
from cerr.roe import dosimetric_models as doseModels


def getFractionCorrectionType(modelFile):
    """Return the fractionation-correction type a model requires.

    Args:
        modelFile (str): built-in model name or path to a model parameter
            JSON file (same accepted forms as dosimetric_models.run).

    Returns:
        "frxSize", "frxNum", or None if the model needs no correction.
    """
    if isinstance(modelFile, str) and ".json" not in modelFile:
        modelFile = doseModels.mapModelToFile(modelFile)
    with open(modelFile, "r") as f:
        model = json.load(f)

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
