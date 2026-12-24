"""Structure derivations (seg/structures.py): each derived structure comes out under
the name the dosimetric model expects (its STRUCTURE_REGISTRY key), from the
structures CT_HN_SMIT outputs.

pyCERR's structure operations and DVH are replaced with stand-ins that check their input
structures exist and add the output by name, so no image data is needed.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from validate.seg import structures

# CT_HN_SMIT's output structures
SMIT_STRUCTURES = ["Brainstem", "Parotid_L", "Parotid_R", "Submandibular_L", "Submandibular_R",
                   "Mandible", "Oral_Cavity", "SpinalCord", "Pterygoid_L", "Pterygoid_R",
                   "Masseter_L", "Masseter_R", "Thyroid", "Larynx", "BrachialPlexus_L", "BrachialPlexus_R"]


def _struct(name):
    return SimpleNamespace(structureName=name)


# Stand-in mean doses (Gy): the right parotid is the contralateral (lower-dose) one
MEAN_DOSE = {"Parotid_L": 30.0, "Parotid_R": 12.0}


def _requireStructures(planC, names):
    available = [s.structureName for s in planC.structure]
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"Missing input structure(s): {missing}")


@pytest.fixture
def planC(monkeypatch):
    """A planC holding CT_HN_SMIT's outputs, with pyCERR's structure operations stubbed."""
    def structUnion(names, planC, unionStructName):
        _requireStructures(planC, names)
        planC.structure.append(_struct(unionStructName))
        return planC

    def structDiff(name1, name2, planC, diffStructName):
        _requireStructures(planC, [name1, name2])
        planC.structure.append(_struct(diffStructName))
        return planC

    def runSegModel(modelName, planC, scanNum, paramDict):
        assert set(paramDict["structNameDict"]) == {"left_parotid", "right_parotid", "left_masseter",
                                                    "right_masseter", "mandible"}
        _requireStructures(planC, list(paramDict["structNameDict"].values()))
        planC.structure += [_struct("leftSCRR"), _struct("rightSCRR")]
        return None, None, planC

    def getDVH(structNum, doseNum, planC):
        assert doseNum == 0
        return np.array([MEAN_DOSE.get(planC.structure[structNum].structureName, 0.0)]), np.array([1.0]), 0

    monkeypatch.setattr(structures.cerrStr, "structUnion", structUnion)
    monkeypatch.setattr(structures.cerrStr, "structDiff", structDiff)
    monkeypatch.setattr(structures.segModels, "run", runSegModel)
    monkeypatch.setattr(structures.cerrDvh, "getDVH", getDVH)
    return SimpleNamespace(scan=[SimpleNamespace(scanUID="CT")], dose=[SimpleNamespace(assocScanUID="CT")],
                           structure=[_struct(name) for name in SMIT_STRUCTURES])


# Structures a recipe uses that are themselves derived first (classic recipes run first)
PREREQUISITES = {"Contralateral parotid-SCRR": ["Contralateral SCRR"]}


def _derive(planC, structName):
    for prerequisite in PREREQUISITES.get(structName, []):
        _, planC = _derive(planC, prerequisite)
    return structures.getDerivation(structName).deriveFn(planC, 0)


@pytest.mark.parametrize("structName", list(structures.STRUCTURE_REGISTRY))
def test_derivedStructureHasModelName(planC, structName):
    structNum, planC = _derive(planC, structName)
    assert planC.structure[structNum].structureName == structName


@pytest.mark.parametrize("left, right, side", [(30.0, 12.0, "right"), (10.0, 25.0, "left")])
def test_contralateralSCRRIsOnTheLowerDoseParotid(planC, monkeypatch, left, right, side):
    monkeypatch.setitem(MEAN_DOSE, "Parotid_L", left)
    monkeypatch.setitem(MEAN_DOSE, "Parotid_R", right)
    structNum, planC = _derive(planC, "Contralateral SCRR")
    names = [s.structureName for s in planC.structure]
    other = "left" if side == "right" else "right"
    assert f"{other}SCRR" in names and f"{side}SCRR" not in names
    assert names[structNum] == "Contralateral SCRR"


def test_contralateralNeedsDoseChoiceWithSeveralDoses(planC):
    planC.dose.append(SimpleNamespace(assocScanUID="CT"))
    with pytest.raises(ValueError, match="2 associated doses"):
        _derive(planC, "Contralateral SCRR")


def test_contralateralStopsOnEmptyParotid(planC, monkeypatch):
    monkeypatch.setattr(structures.cerrDvh, "getDVH", lambda num, dose, p: (np.array([]), np.array([]), 1))
    with pytest.raises(ValueError, match="has no voxels"):
        _derive(planC, "Contralateral SCRR")


def test_requiredAiModels(monkeypatch):
    """Each AI model once, with pyCERR's number; classic recipes and unregistered structures add nothing."""
    monkeypatch.setattr(structures.model_list, "MODELS", {12: {"name": "CT_HN_SMIT"}})
    assert structures.getRequiredAiModels(["Contralateral SCRR", "Oral cavity", "Submandibular glands",
                                           "Spinal cord"]) == {"CT_HN_SMIT": 12}


def test_recipesAiModelsAreInPycerr():
    """Raises if a recipe names an AI model that isn't in pyCERR's model list."""
    assert structures.getRequiredAiModels(structures.STRUCTURE_REGISTRY)
