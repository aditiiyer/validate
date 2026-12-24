"""Registry mapping a required structure to the auto-segmentation method.
Contains functions to:
- Transform raw AI outputs to the structures required to run a dosimetric model including
operations such as union, intersection, diff etc.
- Identify the structures required by a dosimetric model, and apply a user-supplied name mapping.

Structures with derivation recipes (STRUCTURE_REGISTRY, end of this file): Oral cavity, Submandibular glands,
Contralateral SCRR, Contralateral parotid-SCRR
"""

import json
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np

import cerr.dataclasses.structure as cerrStr
from cerr import dvh as cerrDvh
from cerr.ai_models import model_list
from cerr.segmentation import models as segModels
from cerr.roe import dosimetric_models as doseModels

@dataclass
class StructureDerivation:
    """How to make one structure: the function that derives it, and the AI model whose outputs it uses, if any."""
    deriveFn: Callable # deriveFn(planC) -> (structNum, planC): post-process auto-seg outputs,
                       # returns index of new structure and updated planC.
    aiModelName: str = None # As in pyCERR's model list, which gives its number
    type: str = 'AI' # 'AI' or 'classic'

STRUCTURE_REGISTRY: dict[str, StructureDerivation] = {}

def getDerivation(structName):
    """Return the StructureDerivation for structName, or None if no
    derivation is registered yet.

    Args:
        structName (str): the structure, as named in the model.

    Returns:
        StructureDerivation: the recipe, or None.
    """
    return STRUCTURE_REGISTRY.get(structName)


def getRequiredAiModels(structNames):
    """The AI models whose outputs the structures' recipes use.

    Args:
        structNames (iterable of str): the structures, as named in the model.

    Returns:
        dict: {model name: model number}, each model once, in the order the structures are listed,
        e.g. {"CT_HN_SMIT": 7}. Structures with a classic recipe, or none, add nothing. The numbers
        are pyCERR's; a name not in its model list raises ValueError.

    Raises:
        ValueError: a recipe's AI model isn't in pyCERR's model list.
    """
    derivations = [getDerivation(name) for name in structNames]
    names = [d.aiModelName for d in derivations if d is not None and d.aiModelName]
    return {name: model_list.resolveModel(name)[0] for name in names}


def loadModelJSON(modelFile):
    """Load a model's parameter dict.

    Args:
        modelFile (str or dict): a built-in model name, a path to a parameter JSON file, or a dict (returned as-is).

    Returns:
        dict: the model parameters.
    """
    if isinstance(modelFile, dict):
        return modelFile
    if isinstance(modelFile, str) and ".json" not in modelFile:
        modelFile = doseModels.mapModelToFile(modelFile)
    with open(modelFile, "r") as f:
        return json.load(f)


def getRequiredStructures(modelFile):
    """Return the structure names a model requires or an empty list if none.

    Args:
        modelFile (str or dict): as for loadModelJSON.

    Returns:
        list[str]: the names.

    Raises:
        ValueError: the model's "structures" entry isn't a dict, list or text.
    """
    model = loadModelJSON(modelFile)
    modelStructs = model.get("parameters", {}).get("structures")

    if modelStructs is None:
        return []
    if isinstance(modelStructs, dict):
        return list(modelStructs.keys())
    if isinstance(modelStructs, str):
        return [modelStructs]
    if isinstance(modelStructs, list):
        return list(modelStructs)
    raise ValueError(
        f"Unrecognized 'structures' entry in model parameters: {modelStructs!r}")


def applyStructureNameMap(modelFile, structNameMap):
    """Return a copy of the model dict with required structures renamed to
     dataset-specific versions.

    Args:
        modelFile: model name, JSON path, or dict (see loadModelDict).
        structNameMap (dict): {modelStructName: datasetStructName}. A
            missing or blank mapping for a structure leaves its name
            unchanged.

    Returns:
        dict: a copy of the model dict with parameters.structures renamed.
    """
    model = loadModelJSON(modelFile)
    if not structNameMap:
        return model

    modelStructs = model.get("parameters", {}).get("structures")

    def _rename(name):
        """The dataset's name for a structure, or its own name if it has no mapping."""
        return structNameMap.get(name) or name

    if isinstance(modelStructs, dict):
        renamed = {_rename(name): params for name, params in modelStructs.items()}
    elif isinstance(modelStructs, str):
        renamed = _rename(modelStructs)
    elif isinstance(modelStructs, list):
        renamed = [_rename(name) for name in modelStructs]
    else:
        return model

    newModel = dict(model)
    newModel["parameters"] = dict(model["parameters"])
    newModel["parameters"]["structures"] = renamed
    return newModel


#--------------------------------------------------------------
# Derive structures required by dosimetric models
#--------------------------------------------------------------
def _getIndex(planC, strName):
    """Index of the first structure in planC with a name.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        strName (str): the structure's name, matched in full.

    Returns:
        int: index into planC.structure.

    Raises:
        ValueError: planC has no such structure.
    """
    strList = [s.structureName for s in planC.structure]
    matches = cerrStr.getMatchingIndex(strName, strList, 'exact')
    if not matches:
        raise ValueError(f"Structure '{strName}' not found.")
    return matches[0]

def _identifyContralateralStructure(planC, scanNum,
                                    structNumV,doseNum=None):
    """The structure with the lowest mean dose, taken as the contralateral one.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container.
        scanNum (int): index of the scan the dose is associated with; used if doseNum is None.
        structNumV (list[int]): indices of the structures to choose from (e.g. left and right).
        doseNum (int or None): index of the dose; None uses the one dose associated with scanNum.

    Returns:
        int: the structure's index.

    Raises:
        ValueError: doseNum is None and scanNum doesn't have exactly one dose, or a structure has no voxels.
    """
    if doseNum is None:
        scanUID = planC.scan[scanNum].scanUID
        doseNum = [num for num, dose in enumerate(planC.dose) if dose.assocScanUID == scanUID]
        if len(doseNum) != 1:
            raise ValueError(f"Found {len(doseNum)} associated doses. Specify doseNum to choose one.")
        else:
            doseNum = doseNum[0]

    lowVal = np.inf
    for structIdx in structNumV:
        dosesV, volsV, isError = cerrDvh.getDVH(structIdx, doseNum, planC)
        if isError:
            raise ValueError(f"Structure '{planC.structure[structIdx].structureName}' has no voxels.")
        meanDose = cerrDvh.meanDose(dosesV, volsV)
        if meanDose < lowVal:
            contraIdx = structIdx
            lowVal = meanDose

    return contraIdx

def deriveOralCavity(planC, scanNum):
    """Oral cavity: the AI model's Oral_Cavity, renamed.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container, with the AI model's outputs.
        scanNum (int): index of the scan (not used).

    Returns:
        tuple: (structNum, planC), the structure's index and the updated plan container.
    """
    structNum = _getIndex(planC, 'Oral_Cavity')
    planC.structure[structNum].structureName = 'Oral cavity'
    return structNum, planC


def deriveSubmandibularGlands(planC, scanNum):
    """Submandibular glands: the union of the AI model's left and right glands.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container, with the AI model's outputs.
        scanNum (int): index of the scan (not used).

    Returns:
        tuple: (structNum, planC), the structure's index and the updated plan container.
    """
    outStructName = 'Submandibular glands'
    planC = cerrStr.structUnion(['Submandibular_L','Submandibular_R'], planC, unionStructName=outStructName)
    structNum = len(planC.structure)-1
    return structNum, planC


def deriveContralateralSCRR(planC, scanNum, doseNum=None):
    """SCR region of the contralateral parotid. doseNum defaults to the one dose associated with scanNum.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container, with the parotids, masseters and mandible
            (Parotid_L, Parotid_R, Masseter_L, Masseter_R, Mandible).
        scanNum (int): index of the scan.
        doseNum (int or None): index of the dose used to tell which parotid is contralateral.

    Returns:
        tuple: (structNum, planC), the structure's index and the updated plan container.
    """
    outStructName = 'Contralateral SCRR'
    modelName = 'SCRR' #Returns `leftSCRR`, `rightSCRR`.
    paramDict = {'structNameDict': {'left_parotid': 'Parotid_L', 'right_parotid': 'Parotid_R',
                                    'left_masseter': 'Masseter_L', 'right_masseter': 'Masseter_R',
                                    'mandible': 'Mandible'}}
    __, __, planC = segModels.run(modelName, planC, scanNum, paramDict)

    # Identify contralateral SCRR
    structNumV = []
    structNumV.append(_getIndex(planC, 'Parotid_L'))
    structNumV.append(_getIndex(planC, 'Parotid_R'))
    contraStructNum = _identifyContralateralStructure(planC, scanNum, structNumV, doseNum)
    contraStructName = planC.structure[contraStructNum].structureName
    if 'L' in contraStructName:
        structNum = _getIndex(planC, 'leftSCRR')
    else:
        structNum = _getIndex(planC, 'rightSCRR')

    planC.structure[structNum].structureName = outStructName
    return structNum, planC


def deriveContralateralParotidMinusSCRR(planC, scanNum, doseNum=None):
    """Contralateral parotid without its SCR region.

    Args:
        planC (cerr.plan_container.PlanC): patient's plan container, with Parotid_L, Parotid_R and the
            derived Contralateral SCRR.
        scanNum (int): index of the scan.
        doseNum (int or None): index of the dose used to tell which parotid is contralateral; None uses the
            one dose associated with scanNum.

    Returns:
        tuple: (structNum, planC), the structure's index and the updated plan container.
    """
    outStructName = 'Contralateral parotid-SCRR'

    # Identify contralateral parotid
    structNumV = []
    structNumV.append(_getIndex(planC, 'Parotid_L'))
    structNumV.append(_getIndex(planC, 'Parotid_R'))
    structNum = _identifyContralateralStructure(planC, scanNum, structNumV, doseNum)
    contraStructName = planC.structure[structNum].structureName

    # Subtract SCRR
    planC = cerrStr.structDiff(contraStructName,'Contralateral SCRR',
                               planC, diffStructName=outStructName)
    structNum = len(planC.structure) - 1
    return structNum, planC


#---------------------------------------------------------------
# Build registry of structures required across dosimetric models
#---------------------------------------------------------------
STRUCTURE_REGISTRY["Oral cavity"] = StructureDerivation(aiModelName="CT_HN_SMIT", deriveFn=deriveOralCavity, type='AI')
STRUCTURE_REGISTRY["Submandibular glands"] = StructureDerivation(aiModelName="CT_HN_SMIT", deriveFn=deriveSubmandibularGlands, type='AI')
STRUCTURE_REGISTRY["Contralateral SCRR"] = StructureDerivation(deriveFn=deriveContralateralSCRR, type='classic')
STRUCTURE_REGISTRY["Contralateral parotid-SCRR"] = StructureDerivation(aiModelName="CT_HN_SMIT", deriveFn=deriveContralateralParotidMinusSCRR, type='AI')