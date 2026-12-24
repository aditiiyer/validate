"""Hyperparameters of the dosimetric models (modeling/apply_model.py): the values allowed, and
predictions made with them by pyCERR."""

import numpy as np
import pytest

from validate.modeling import apply_model

COX = {"function": "coxFn",
       "parameters": {"structures": {}, "age": {"weight": 0.1, "val": None},
                      "baselineHazard": {"weight": 1, "valByTime": {"12": 0.2, "24": 0.4}}},
       "hyperParameters": {"timeMonths": {"desc": {"12 months": 12, "24 months": 24}},
                           "outputType": {"val": "survival", "desc": {"Survival": "survival", "Hazard": "hazard"}}}}


def test_listHyperParams():
    assert apply_model.listHyperParams(COX) == {
        "timeMonths": {"val": None, "options": {"12 months": 12, "24 months": 24}},
        "outputType": {"val": "survival", "options": {"Survival": "survival", "Hazard": "hazard"}}}


def test_predictedRisksUseTheHyperParams():
    survival = apply_model.predictedRisks(COX, [{"age": 0}, {"age": 10}], {"timeMonths": 24, "outputType": "survival"})
    np.testing.assert_allclose(survival, [np.exp(-0.4), np.exp(-0.4 * np.exp(1))])


@pytest.mark.parametrize("timeMonths, expected", [(12, 0.2), (36, None)], ids=["published", "not published"])
def test_baselineHazard(timeMonths, expected):
    assert apply_model.baselineHazard(COX, timeMonths) == expected
