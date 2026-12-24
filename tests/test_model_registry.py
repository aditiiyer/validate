"""The AI model install record and its weights hash (seg/model_registry.py)."""

import os

import pytest

from cerr.ai_models import install_utils

from validate.seg import model_registry

MODEL = "CT_HeadAndNeck_OARs"
MODEL_NUM = 3


@pytest.fixture
def install(tmp_path, monkeypatch):
    """An empty install folder for MODEL, with the install record kept in tmp_path."""
    monkeypatch.setattr(model_registry, "REGISTRY_PATH", tmp_path / "ai_model_installs.yaml")
    installDir = tmp_path / "models"
    modelName, repo, _ = install_utils.getModel(MODEL_NUM)
    repoPath = installDir / repo
    (repoPath / "weights").mkdir(parents=True)
    (repoPath / "models.yaml").write_text(f"models:\n  {modelName}:\n    description: test\n")
    return installDir, repoPath / "weights", modelName


def test_weightsHashedAtInstall(install):
    installDir, weightsDir, modelName = install
    (weightsDir / f"{modelName}.pt").write_bytes(b"weights v1")
    model_registry.recordInstall(MODEL_NUM, modelName, installDir)

    entry = model_registry.readRegistry()[str(MODEL_NUM)]
    assert entry["weightsSha256"]
    assert entry["weightsStamp"]["size"] == len(b"weights v1")
    assert model_registry.getWeightsHash(MODEL_NUM) == entry["weightsSha256"]


def _writeWeightsFile(weightsDir, modelName):
    (weightsDir / f"{modelName}.pt").write_bytes(b"weights v1")


def _writeWeightsFolder(weightsDir, modelName):
    (weightsDir / modelName / "fold0").mkdir(parents=True)
    (weightsDir / modelName / "fold0" / "model.pt").write_bytes(b"a")
    (weightsDir / modelName / "plans.json").write_bytes(b"b")


def _replaceWithLargerFile(weightsDir, modelName):
    (weightsDir / f"{modelName}.pt").write_bytes(b"weights v2, longer")


def _replaceWithSameSizeNewerFile(weightsDir, modelName):
    weightsFile = weightsDir / f"{modelName}.pt"
    weightsFile.write_bytes(b"weights v2")
    later = os.stat(weightsFile).st_mtime + 10
    os.utime(weightsFile, (later, later))


def _changeFileInFolder(weightsDir, modelName):
    (weightsDir / modelName / "plans.json").write_bytes(b"changed")


@pytest.mark.parametrize("writeWeights, changeWeights", [
    (_writeWeightsFile, _replaceWithLargerFile),
    (_writeWeightsFile, _replaceWithSameSizeNewerFile),
    (_writeWeightsFolder, _changeFileInFolder),
], ids=["larger file", "same size, newer file", "file in weights folder"])
def test_changedWeightsHashedAgain(install, writeWeights, changeWeights):
    installDir, weightsDir, modelName = install
    writeWeights(weightsDir, modelName)
    model_registry.recordInstall(MODEL_NUM, modelName, installDir)
    oldHash = model_registry.getWeightsHash(MODEL_NUM)

    changeWeights(weightsDir, modelName)
    newHash = model_registry.getWeightsHash(MODEL_NUM)
    assert newHash != oldHash
    assert model_registry.readRegistry()[str(MODEL_NUM)]["weightsSha256"] == newHash


def test_weightsAddedAfterInstallAreHashed(install):
    installDir, weightsDir, modelName = install
    model_registry.recordInstall(MODEL_NUM, modelName, installDir)
    assert model_registry.readRegistry()[str(MODEL_NUM)]["weightsSha256"] is None
    assert model_registry.getWeightsHash(MODEL_NUM) is None

    (weightsDir / f"{modelName}.pt").write_bytes(b"weights v1")
    assert model_registry.getWeightsHash(MODEL_NUM) is not None


def test_useInstallRecordsNewFolder(install):
    installDir, weightsDir, modelName = install
    (weightsDir / f"{modelName}.pt").write_bytes(b"weights v1")
    model_registry.useInstall(MODEL_NUM, modelName, installDir)
    entry = model_registry.readRegistry()[str(MODEL_NUM)]
    assert entry["installDir"] == str(installDir)
    assert entry["weightsSha256"]
