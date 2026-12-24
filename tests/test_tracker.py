"""A Segment output (seg/tracker.py): recipes' methods, the data folder's structure names, and the
manifest a segmentation run writes and a stage's run reads."""

import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from validate import logs
from validate.core import analysis
from validate.seg import tracker

from conftest import RAW_SETTINGS


# ---------------------------------------------------------------- recipes (the registry in structures.py)

def test_methodLabels():
    assert tracker.methodLabel("Oral cavity") == "CT_HN_SMIT"
    assert tracker.methodLabel("Contralateral SCRR") == tracker.BUILT_IN
    assert tracker.methodLabel("Spinal cord") is None


# ---------------------------------------------------------------- the data

def _rtstruct(path, names):
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.481.3"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.Modality = "RTSTRUCT"
    rois = []
    for i, name in enumerate(names, start=1):
        roi = Dataset()
        roi.ROINumber = i
        roi.ROIName = name
        rois.append(roi)
    ds.StructureSetROISequence = rois
    ds.save_as(str(path), enforce_file_format=True)


def test_findStructureNames(tmp_path):
    for ptId, names in (("pt1", ["Parotid_L", "OralCav"]), ("pt2", ["Oral Cavity"])):
        (tmp_path / ptId).mkdir()
        _rtstruct(tmp_path / ptId / "RS.dcm", names)
        (tmp_path / ptId / "notes.txt").write_text("not DICOM")
    assert tracker.findStructureNames(str(tmp_path)) == {"pt1": ["OralCav", "Parotid_L"], "pt2": ["Oral Cavity"]}


def test_outputFolderMustBeOutsideTheData(tmp_path):
    assert tracker.checkOutputDir("", str(tmp_path)) == ["Select the output folder."]
    assert tracker.checkOutputDir(str(tmp_path / "out"), str(tmp_path)) == [
        "Choose an output folder outside the data folder."]
    assert tracker.checkOutputDir(str(tmp_path / "out"), str(tmp_path / "data")) == []


def test_segmentedStructuresNeedASegmentOutput():
    settings = {**RAW_SETTINGS, "model": {"name": "Test model", "file": "/m.json"},
                "structures": {"Oral cavity": {"source": "segmented"}}}
    with pytest.raises(ValueError, match="input.segmentations_dir is required for 'segmented' structures"):
        analysis.checkSettings(settings)
    analysis.checkSettings(settings, complete=False)                       # fine while being chosen


# ---------------------------------------------------------------- the manifest

@pytest.fixture
def segmentOutput(tmp_path):
    """A Segment output folder whose stopped run (pt1 OK) was resumed (pt2 failed)."""
    dataDir = tmp_path / "data"
    for ptId in ("pt1", "pt2", "pt3"):
        (dataDir / ptId).mkdir(parents=True)
    outDir = tmp_path / "seg_out"
    analysisDir = outDir / "analysis"
    analysisDir.mkdir(parents=True)
    (analysisDir / "model.json").write_text('{"function": "logitFn", "parameters": {}}')
    settings = {**RAW_SETTINGS, "gui": "segmentation",
                "input": {**RAW_SETTINGS["input"], "data_dir": str(dataDir)},
                "model": {"name": "Test model", "file": str(analysisDir / "model.json")},
                "structures": {"Oral cavity": {"source": "existing", "name": "OralCav"},
                               "Contralateral SCRR": {"source": "derive"}}}
    analysis.saveSettings(settings, str(analysisDir))
    files = {"Contralateral SCRR": "results/r1/segmentations/pt1/pt1_Contralateral SCRR_autoseg.nii.gz"}
    (outDir / files["Contralateral SCRR"]).parent.mkdir(parents=True)
    (outDir / files["Contralateral SCRR"]).write_bytes(b"mask")

    first = logs.TaskLog.start(str(analysisDir), tracker.TASK, settings)
    first.recordPatient("pt1", derived_files=files)
    first.finish(logs.STOPPED)
    second = logs.TaskLog.start(str(analysisDir), tracker.TASK, settings, resume=True)
    second.recordError("pt2", "Derive: no dose")
    second.finish()
    tracker.writeManifest(str(outDir))
    return outDir, files


def test_manifestCoversTheWholeChain(segmentOutput):
    outDir, files = segmentOutput
    manifest = tracker.readManifest(str(outDir))

    assert manifest["status"] == logs.FINISHED and manifest["total_patients"] == 3
    assert manifest["structures"] == {"Oral cavity": {"source": "existing", "name": "OralCav"},
                                      "Contralateral SCRR": {"source": "derive", "method": "built-in"}}
    assert manifest["patients"] == {"pt1": {"status": logs.STATUS_OK, "files": files},
                                    "pt2": {"status": logs.STATUS_ERROR, "files": {}}}
    summary = tracker.summary(manifest)
    assert (summary.total, summary.done, summary.ready, summary.errors) == (3, 2, 1, 1)


def test_stageStructures(segmentOutput):
    outDir, _ = segmentOutput
    assert tracker.stageStructures(tracker.readManifest(str(outDir))) == {
        "Oral cavity": {"source": "existing", "name": "OralCav"},
        "Contralateral SCRR": {"source": "segmented"}}


def test_savedStructureFiles(segmentOutput):
    outDir, files = segmentOutput
    assert tracker.savedStructureFiles(str(outDir), "pt1", ["Contralateral SCRR"]) == {
        "Contralateral SCRR": str(outDir / files["Contralateral SCRR"])}
    with pytest.raises(ValueError, match="Segmentation failed for this patient"):
        tracker.savedStructureFiles(str(outDir), "pt2", ["Contralateral SCRR"])
    with pytest.raises(ValueError, match="Required structures missing from segmentations_dir .* "
                                         "for this patient: Contralateral SCRR"):
        tracker.savedStructureFiles(str(outDir), "pt3", ["Contralateral SCRR"])
    with pytest.raises(ValueError, match="Required structures missing from segmentations_dir .* "
                                         "for this patient: Oral cavity"):
        tracker.savedStructureFiles(str(outDir), "pt1", ["Oral cavity"])


def test_noManifestWithoutARun(tmp_path):
    assert tracker.writeManifest(str(tmp_path)) is None
    assert tracker.readManifest(str(tmp_path)) is None
    with pytest.raises(ValueError, match="Not a Segment output"):
        tracker.savedStructureFiles(str(tmp_path), "pt1", ["Oral cavity"])
