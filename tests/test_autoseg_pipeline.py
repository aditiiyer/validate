"""Installing AI models (seg/autoseg_pipeline.py). pyCERR's installer is replaced with a stand-in."""

from cerr.ai_models import install_utils

from validate.seg import autoseg_pipeline


def test_stoppedInstallDeletesUnfinishedDownloads(tmp_path, monkeypatch):
    _, repo, _ = install_utils.getModel(3)
    weightsDir = install_utils.getRepoPath(repo, str(tmp_path)) / "weights"
    stopped = []

    def killedInstall(modelNum, installDir, **options):
        (weightsDir / ".get_weights_1").mkdir(parents=True)
        (weightsDir / "finished.pt").write_bytes(b"weights")
        stopped.append(True)
        raise RuntimeError("killed")

    monkeypatch.setattr(autoseg_pipeline.install_utils, "main", killedInstall)
    monkeypatch.setattr(autoseg_pipeline.model_registry, "getInstallInfo", lambda num: (False, None))
    results = autoseg_pipeline.installMissingModels([3, 7], str(tmp_path), shouldStop=lambda: bool(stopped))

    assert results == [(3, False, "killed")]            # the second model isn't started
    assert [f.name for f in weightsDir.iterdir()] == ["finished.pt"]
