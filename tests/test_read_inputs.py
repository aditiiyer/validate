"""Reading patient inputs (data_io/read_inputs.py)."""

import re
import warnings
from types import SimpleNamespace

import pandas as pd
import pytest

from validate.data_io.read_inputs import inferFileFormat, getFractionation, getDoseIndex


# inferFileFormat tells DICOM from NIfTI/NRRD

def _writeDicom(path):
    # is_dicom only checks for the 128-byte preamble followed by "DICM"
    path.write_bytes(b"\0" * 128 + b"DICM")


def _writeFiles(folder, names):
    for name in names:
        if name.endswith("/"):
            (folder / name).mkdir()
        elif name.endswith(".dcm") or name == "RS1":
            _writeDicom(folder / name)
        else:
            (folder / name).write_text("x")


@pytest.mark.parametrize("fileNames, expected", [
    (["scan.nii"], "nifti_nrrd"), (["scan.nii.gz"], "nifti_nrrd"), (["scan.nrrd"], "nifti_nrrd"),
    (["SCAN.NII.GZ"], "nifti_nrrd"),
    (["CT1.dcm", "RS1", "notes.txt"], "dicom"),       # DICOM files needn't have an extension
], ids=["nii", "nii.gz", "nrrd", "upper case", "dicom"])
def test_inferFileFormat(tmp_path, fileNames, expected):
    _writeFiles(tmp_path, fileNames)
    assert inferFileFormat(tmp_path) == expected


@pytest.mark.parametrize("fileNames, message", [
    (["CT1.dcm", "scan.nii.gz"], "holds both DICOM and NIfTI/NRRD"),
    ([], "No DICOM, NIfTI or NRRD files found"),
    (["notes.txt"], "No DICOM, NIfTI or NRRD files found"),
    (["scan.nii.gz/"], "No DICOM, NIfTI or NRRD files found"),      # a folder, not a file
], ids=["mixed formats", "empty", "no image files", "subfolder only"])
def test_inferFileFormatRaises(tmp_path, fileNames, message):
    _writeFiles(tmp_path, fileNames)
    with pytest.raises(ValueError, match=message):
        inferFileFormat(tmp_path)


# getFractionation fills in the missing value

def _row(**values):
    columns = {"rx": "Prescribed dose (Gy)", "size": "Fraction size (Gy)", "num": "Fraction number"}
    return pd.Series({columns[key]: value for key, value in values.items()}, name="pt1", dtype=object)


@pytest.mark.parametrize("row, expected", [
    (_row(rx="70", size="2", num="35"), (2.0, 35.0)),
    (_row(rx="70", num="35"), (2.0, 35.0)),
    (_row(rx="70", size="2"), (2.0, 35.0)),
    (_row(size="2", num="35"), (2.0, 35.0)),
    (_row(size="2"), (2.0, None)),
    (_row(rx="70"), (None, None)),
    (_row(rx="", size=" ", num=None), (None, None)),
    (None, (None, None)),
    pytest.param(_row(rx="70", size="3"), (3.0, pytest.approx(70 / 3)),
                 marks=pytest.mark.filterwarnings("ignore:.*is not a whole number")),
], ids=["all given", "size from rx and num", "num from rx and size", "no rx",
        "size only", "rx only", "blank cells", "no plan row", "non-whole fraction number"])
def test_fractionation(row, expected):
    assert getFractionation(row) == expected


@pytest.mark.parametrize("size, warned", [("3", True), ("2", False)],
                         ids=["70/3 fractions", "70/2 fractions"])
def test_warnsIfFractionNumberNotWhole(size, warned):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getFractionation(_row(rx="70", size=size))
    assert any("is not a whole number" in str(w.message) for w in caught) == warned


# A non-numeric value gives a clear error

@pytest.mark.parametrize("row, column", [
    (_row(size="two"), "Fraction size (Gy)"),
    (_row(rx="70 Gy", num="35"), "Prescribed dose (Gy)"),
    (_row(rx="70", size="2", num="35 fx"), "Fraction number"),
])
def test_nonNumericValueRaises(row, column):
    with pytest.raises(ValueError, match=re.escape(f"pt1: '{column}' must be a number")):
        getFractionation(row)


# getDoseIndex picks the dose to use

def _planC(*doseFileNames):
    return SimpleNamespace(dose=[SimpleNamespace(doseFileName=name) for name in doseFileNames])


def _planRow(planName):
    return pd.Series({"Plan name": planName}, name="pt1", dtype=object)


THREE_DOSES = ("/pt1/RD1.dcm", "/pt1/RD2.dcm", "/pt1/RD3.dcm")


@pytest.mark.parametrize("doseFiles, planRow, expected", [
    (("/pt1/RD1.dcm",), None, 0),
    ((), None, None),                       # run.runAISeg then uses the first scan
    (THREE_DOSES, _planRow("RD2.dcm"), 1),
    (THREE_DOSES, _planRow("/elsewhere/RD2.dcm"), 1),       # only the file name is matched
], ids=["single dose", "no dose", "plan name", "plan name as path"])
def test_doseSelected(doseFiles, planRow, expected):
    assert getDoseIndex(_planC(*doseFiles), "pt1", planRow) == expected


@pytest.mark.parametrize("doseFiles, planRow, message", [
    (("RD1.dcm", "RD2.dcm"), None, "Found 2 doses; provide a 'Plan name'"),
    (("RD1.dcm", "RD2.dcm"), _planRow(None), "Found 2 doses; provide a 'Plan name'"),
    (("RD1.dcm", "RD2.dcm"), _planRow("  "), "Found 2 doses; provide a 'Plan name'"),
    (("RD1.dcm", "RD2.dcm"), _planRow("RD9.dcm"), "does not match any of the 2 dose files"),
    (("/a/RD1.dcm", "/b/RD1.dcm"), _planRow("RD1.dcm"), "matches multiple doses"),
], ids=["no plan row", "no plan name", "blank plan name", "unmatched plan name", "several matches"])
def test_doseSelectionRaises(doseFiles, planRow, message):
    with pytest.raises(ValueError, match=message):
        getDoseIndex(_planC(*doseFiles), "pt1", planRow)


# discoverPatients skips analysis folders inside the cohort folder

def test_analysisFoldersNotPatients(tmp_path):
    from validate.data_io.read_inputs import discoverPatients
    (tmp_path / "pt1").mkdir()
    (tmp_path / "analysis_Xerostomia (grade 2+)").mkdir()
    (tmp_path / "analysis_Xerostomia (grade 2+)" / "analysis.yaml").write_text("{}")
    (tmp_path / "_autoseg_logs").mkdir()
    assert discoverPatients(tmp_path) == [("pt1", str(tmp_path / "pt1"))]
