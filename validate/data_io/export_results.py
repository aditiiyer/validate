"""Results workbooks (Excel), two per center, model, stage and sub-population:
shared   Data summary, Run summary and Model performance; aggregate only.
internal Predicted outcomes, one row per analysed patient; stays at the site.

Tool-specific wording (file prefix, stage, exclusions, outcome, data functions) comes from the run
log's "tool" entry.
"""

import importlib
import math
import os
import re

import sklearn.metrics as sklearnMetrics
import sksurv.metrics as sksurvMetrics
import statsmodels.api as sm
from cerr.roe import dosimetric_models as doseModels
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sksurv.linear_model.coxph import BreslowEstimator
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

from validate.evaluation import comparison, metrics

FONT_SIZE = 14
BODY_FONT = Font(size=FONT_SIZE)
HEADER_FONT = Font(bold=True, size=FONT_SIZE)
HEADER_FILL = PatternFill("solid", fgColor="F2F2F2")
SECTION_FONT = Font(bold=True, size=18, color="FFFFFF")
SECTION_FILL = PatternFill("solid", fgColor="595959")
SECTION_HEIGHT = 30
SUBSECTION_FONT = Font(bold=True, size=FONT_SIZE + 1, color="1F4E79")
NOTE_FONT = Font(bold=True, size=FONT_SIZE, color="C00000")
MIN_SECTION_COLUMNS = 6
WIDTH_PER_CHARACTER = 1.3
MAX_WIDTH_CHARACTERS = 60
NUMBER_FORMAT = "0.000"
PERCENT_FORMAT = "0.0"

# {pip distribution: display name}, recorded in the run log's software versions
PACKAGES = {"validate": "validate", "pycerr": "pyCERR", "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
            "scikit-learn": "scikit-learn", "scikit-survival": "scikit-survival", "statsmodels": "statsmodels"}
# {import name: pip distribution}
DISTRIBUTIONS = {"validate": "validate", "cerr": "pycerr", "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
                 "sklearn": "scikit-learn", "sksurv": "scikit-survival", "statsmodels": "statsmodels"}


def workbookPaths(log, outDir):
    """{"shared": path, "internal": path}:
    <outDir>/<tool>_<center>_<model>_<stage>[_<horizon>mo][_<sub-population>]_<kind>.xlsx

    Args:
        log (dict): the run log.
        outDir (str): folder the workbooks are written to.

    Returns:
        dict: {"shared": path, "internal": path}.
    """
    center = re.sub(r"[^A-Za-z0-9.-]+", "_", log["center_id"]).strip("_") or "center"
    horizon = _horizon(log)
    parts = [log["tool"]["name"], center, log["model"]["key"], log["stage"], horizon and f"{horizon}mo",
             log["subpopulation"].get("tag")]
    stem = "_".join(part for part in parts if part)
    return {kind: os.path.join(outDir, f"{stem}_{kind}.xlsx") for kind in ("shared", "internal")}


def _horizon(log):
    """The run's follow-up time in months (model.hyperparameters timeMonths), or None.

    Args:
        log (dict): the run log.

    Returns:
        int: months, or None if the model has no follow-up time.
    """
    return (log["model"].get("hyperparameters") or {}).get("timeMonths")


def exportWorkbooks(log, outDir, progress=None):
    """Write the shared and internal workbooks to outDir (replacing files of the same names).

    progress(done, total) is called after each sheet and each save. Returns the paths written.

    Args:
        log (dict): the run log.
        outDir (str): folder to write to; created if needed.
        progress (callable): optional f(done, total) hook.

    Returns:
        list[str]: the paths of the shared and internal workbooks.
    """
    os.makedirs(outDir, exist_ok=True)
    paths = workbookPaths(log, outDir)
    workbooks = {"shared": [("Data summary", _dataSummary), ("Run summary", _runSummary),
                            ("Model performance", _modelPerformance)],
                 "internal": [("Predicted outcomes", _predictedOutcomes)]}
    total = sum(len(sheets) + 1 for sheets in workbooks.values())
    done = 0
    for kind, sheets in workbooks.items():
        book = Workbook()
        book.remove(book.active)
        for title, write in sheets:
            sheet = _Sheet(book, title)
            write(sheet, log)
            sheet.finish()
            done += 1
            if progress:
                progress(done, total)
        book.save(paths[kind])
        done += 1
        if progress:
            progress(done, total)
    return [paths["shared"], paths["internal"]]


class _Sheet:
    """Writes sections of label/value pairs and tables, top to bottom.

    Args:
        book (openpyxl.Workbook): the workbook the sheet is added to.
        title (str): the sheet's name.
    """

    def __init__(self, book, title):
        self.ws = book.create_sheet(title)
        self.row = 1
        self.widths = {}
        self.sections = []

    def section(self, text):
        """A full-width band; call finish() once the sheet is written.

        Args:
            text (str): the section's title.
        """
        if self.row > 1:
            self.row += 1
        self._cell(self.row, 1, text.upper(), SECTION_FONT, sized=False)
        self.sections.append(self.row)
        self.row += 2

    def subsection(self, text):
        """A heading within a section.

        Args:
            text (str): the heading.
        """
        self._cell(self.row, 1, text, SUBSECTION_FONT, sized=False)
        self.row += 1

    def note(self, text):
        """A line of highlighted text.

        Args:
            text (str): the note.
        """
        self._cell(self.row, 1, text, NOTE_FONT, sized=False)
        self.row += 1

    def pairs(self, items):
        """Rows of a label and its value(s), then a blank row.

        Args:
            items (iterable of tuple): (label, value, ...), one per row.
        """
        for label, *values in items:
            self._cell(self.row, 1, label, HEADER_FONT)
            for col, value in enumerate(values, 2):
                self._cell(self.row, col, value)
            self.row += 1
        self.row += 1

    def table(self, headers, rows, formats=None):
        """A header row and the rows below it, then a blank row.

        Args:
            headers (list[str]): column headers.
            rows (iterable of list): the values of each row.
            formats (dict): {column index, from 0: Excel number format} for numbers not shown in NUMBER_FORMAT.
        """
        formats = formats or {}
        for col, header in enumerate(headers, 1):
            cell = self._cell(self.row, col, header, HEADER_FONT)
            cell.fill = HEADER_FILL
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        self.row += 1
        for values in rows:
            for col, value in enumerate(values, 1):
                self._cell(self.row, col, value, numberFormat=formats.get(col - 1))
            self.row += 1
        self.row += 1

    def finish(self):
        """Extend each section band across the columns used."""
        columns = max(self.ws.max_column, MIN_SECTION_COLUMNS)
        for row in self.sections:
            self.ws.row_dimensions[row].height = SECTION_HEIGHT
            for col in range(1, columns + 1):
                self.ws.cell(row, col).fill = SECTION_FILL
            self.ws.cell(row, 1).alignment = Alignment(vertical="center")

    def _cell(self, row, col, value, font=BODY_FONT, numberFormat=None, sized=True):
        """Write one cell. Numbers that aren't finite are left blank.

        Args:
            row (int): row number, from 1.
            col (int): column number, from 1.
            value: the value; numpy scalars are converted to Python ones.
            font (openpyxl.styles.Font): the cell's font.
            numberFormat (str): Excel number format for a float; None uses NUMBER_FORMAT.
            sized (bool): widen the column to fit the value.

        Returns:
            openpyxl.cell.Cell: the cell.
        """
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if hasattr(value, "item"):                     # numpy scalar
            value = value.item()
        cell = self.ws.cell(row, col, value)
        cell.font = font
        if isinstance(value, float):
            cell.number_format = numberFormat or NUMBER_FORMAT
        if sized:
            characters = min(len(str(value)) if value is not None else 0, MAX_WIDTH_CHARACTERS)
            letter = get_column_letter(col)
            self.widths[letter] = max(self.widths.get(letter, 10), (characters + 2) * WIDTH_PER_CHARACTER)
            self.ws.column_dimensions[letter].width = self.widths[letter]
        return cell


def _ci(ci):
    """A confidence interval as two table cells.

    Args:
        ci (sequence or None): [lower, upper].

    Returns:
        tuple: (lower, upper), or (None, None) if there's no interval.
    """
    return (None, None) if not ci or None in ci else tuple(ci)


def _measure(name, value, se, ci):
    """A MEASURE_HEADERS table row.

    Args:
        name (str): the measure.
        value (float): its estimate.
        se (float or None): its standard error.
        ci (sequence or None): its 95% CI, [lower, upper].

    Returns:
        list: the row's values.
    """
    return [name, value, se, *_ci(ci)]


MEASURE_HEADERS = ["Measure", "Estimate", "SE", "95% CI lower", "95% CI upper"]


def _supportedHorizons(log):
    """The horizons a Cox model could be evaluated at.

    Args:
        log (dict): the run log.

    Returns:
        dict: {horizon in months: its metrics}; empty for a logistic model.
    """
    return {h: e for h, e in log["metrics"].get("horizons_months", {}).items() if e["supported"]}


# ---------------------------------------------------------------- shared: Data summary

def _dataSummary(sheet, log):
    """Write the Data summary sheet: the cohort, user settings, sanity checks, data ranges, outcomes and
    comparison to the reference population.

    Args:
        sheet (_Sheet): the sheet to write to.
        log (dict): the run log.
    """
    r = log["records"]
    sheet.section("Data summary")
    sheet.pairs([("Center", log["center_id"]), ("Model", log["model"]["label"]), ("Dataset", log["dataset"]),
                 ("Stage", log["tool"]["stage_label"]), ("Population", log["population"]),
                 ("Sub-population", log["subpopulation"]["description"]),
                 ("Patients in file", r["in_file"]), ("In the model's population", r["in_model_population"]),
                 *[(label, r[key]) for key, label in log["tool"]["exclusion_labels"].items()],
                 ("Selected", r["in_subpopulation"]), ("Analysed (complete cases)", r["analysed"]),
                 ("Excluded for missing model inputs", r["excluded_missing"])])

    fractionation = log["fractionation_correction"]
    corrected = fractionation["selected"] != "No"
    sheet.section("User settings")
    horizon = _horizon(log)
    sheet.pairs([("Fractionation correction", f"Yes ({fractionation['selected']})" if corrected else "No"),
                 ("α/β (Gy)", fractionation["alpha_beta_gy"] if corrected else "Not applicable"),
                 *([("Horizon", f"{horizon} months")] if horizon else []),
                 ("Sub-population", log["subpopulation"]["description"])])

    dataQa = log["data_qa"]
    sheet.section("Sanity checks")
    sheet.subsection("Every row of the CSV")
    sheet.table(["Check", "Rule", "Violations"],
                [[c["check"], c["rule"], (c["violations"] or "None") if c["provided"] else "Not provided"]
                 for c in dataQa["sanity_checks"]])

    summary = log["data_summary"]
    sheet.section("Data range")
    sheet.subsection("Continuous variables")
    sheet.table(["Variable", "N", "N missing", "Mean", "Median", "SD", "Q1", "Q3"],
                [[v["variable"], v["n"], v["missing"], v["mean"], v["median"], v["sd"], v["q1"], v["q3"]]
                 for v in summary["continuous"]])
    sheet.subsection("Categorical variables")
    sheet.table(["Variable", "Value", "N", "%", "N missing"],
                [[v["variable"], v["level"], v["n"], v["percent"], v["missing"]] for v in summary["categorical"]],
                {3: PERCENT_FORMAT})

    sheet.section("Outcomes")
    sheet.table(["Outcome", "Subgroup", "Level", "N", "Events", "Incidence %"],
                [[v["outcome"], v["subgroup"], v["level"], v["n"], v["events"], v["percent"]]
                 for v in summary["incidence"]], {5: PERCENT_FORMAT})

    sheet.section("Comparison to reference population")
    sheet.subsection("Standardized differences vs. reference population")
    sheet.table(["Reference cohort", log["tool"]["outcome_label"], "Field", "CSV column", "N", "Site", "Reference",
                 "Standardized difference", f"Above {comparison.TOLERANCE_SD} (provisional)"],
                [[c["cohort"], c["ril_g3"], c["field"], c["column"], c["n"], c["site"], c["reference"],
                  c["difference_sd"], "Yes" if c["alert"] else "No" if c["site"] else None]
                 for c in dataQa["comparison"]])


# ---------------------------------------------------------------- shared: Model performance

def _modelPerformance(sheet, log):
    """Write the Model performance sheet: the metrics, summary table, comparison with published values,
    recalibration and calibration groups.

    Args:
        sheet (_Sheet): the sheet to write to.
        log (dict): the run log.
    """
    m = log["metrics"]
    d, cal = m["discrimination"], m["calibration"]
    sheet.section("Model performance")
    if "auc" in d:
        sheet.table(MEASURE_HEADERS, [
            _measure("Calibration-in-the-large", cal["citl"], cal["citl_se"], cal["citl_ci"]),
            _measure("Calibration slope", cal["slope"], cal["slope_se"], cal["slope_ci"]),
            _measure("Discrimination: AUC (C-statistic)", d["auc"], d["auc_se"], d["auc_ci"])])
    else:
        rows = [_measure("Calibration slope", cal["slope"], cal["slope_se"], cal["slope_ci"]),
                _measure("Discrimination: Harrell's C", d["harrell_c"], d["harrell_c_se"], d["harrell_c_ci"])]
        for horizon, h in _supportedHorizons(log).items():
            rows.append(_measure(f"Calibration-in-the-large, {horizon} months", h["citl"], h.get("citl_se"),
                                 h.get("citl_ci")) if h["citl"] is not None
                        else [f"Calibration-in-the-large, {horizon} months", h.get("calibration_note")])
            rows.append(_measure(f"AUC (time-dependent), {horizon} months", h["time_auc"], h["time_auc_se"],
                                 h["time_auc_ci"]))
        sheet.table(MEASURE_HEADERS, rows)

    sheet.section("Summary")
    sheet.table(comparison.SUMMARY_COLUMNS,
                [[row[c] for c in comparison.SUMMARY_COLUMNS] for row in log["summary_table"]])
    c = log["comparison_with_published"]
    sheet.section("Comparison with published")
    sheet.pairs([("Local discrimination", c["local_discrimination"]),
                 ("Published discrimination", c["published_discrimination"]),
                 ("Published value source", c["published_source"]),
                 ("Difference (local - published)", c["difference"]),
                 ("Discrimination flag", c["discrimination_flag"]),
                 ("Calibration slope", c["slope"]),
                 ("Slope acceptable range", f"{c['slope_range'][0]}–{c['slope_range'][1]}"),
                 ("Slope within range", c["slope_within_range"])])
    _recalibration(sheet, log.get("recalibration"))
    if "auc" in d:
        sheet.section("Calibration groups")
        _bins(sheet, m["calibration_bins"])
    else:
        binned = {h: e["calibration_bins"] for h, e in _supportedHorizons(log).items() if e.get("calibration_bins")}
        if binned:
            sheet.section("Calibration groups")
        for horizon, bins in binned.items():
            sheet.subsection(f"{horizon} months")
            _bins(sheet, bins)


def _recalibration(sheet, recalibration):
    """Write the recalibration section, if the model was recalibrated.

    Args:
        sheet (_Sheet): the sheet to write to.
        recalibration (dict or None): the run log's "recalibration" entry.
    """
    if not recalibration:
        return
    sheet.section("Recalibration (L2b)")
    if "intercept_shift" in recalibration:
        sheet.table(MEASURE_HEADERS, [
            ["Published intercept", recalibration["published_intercept"], None, None, None],
            _measure("Intercept shift", recalibration["intercept_shift"], recalibration["intercept_shift_se"],
                     recalibration["intercept_shift_ci"]),
            _measure("Recalibrated intercept", recalibration["recalibrated_intercept"], None,
                     recalibration["recalibrated_intercept_ci"])])
    else:
        sheet.table(["Horizon (months)", "Published baseline hazard", "Recalibrated", "SE",
                     "95% CI lower", "95% CI upper", "Note"],
                    [[h, e["published"], e["recalibrated"], e.get("se"), *_ci(e.get("ci")), e.get("reason")]
                     for h, e in recalibration["baseline_hazard_by_month"].items()])
    sheet.pairs([("Method", recalibration["method"]), ("Performance", recalibration["performance"])])


def _bins(sheet, bins):
    """Write a table of calibration groups.

    Args:
        sheet (_Sheet): the sheet to write to.
        bins (list of dict): the groups (see evaluation.metrics.calibrationBins).
    """
    sheet.table(["Group", "N", "Mean predicted risk", "Observed risk"],
                [[i, b["n"], b["mean_predicted"], b["observed"]] for i, b in enumerate(bins, 1)])


# ---------------------------------------------------------------- shared: Run summary

# (metric, function, library): library functions name their own package; validate's own
# functions name the library they are built on
METRIC_FUNCTIONS = {
    "logistic": [("Predicted risk (NTCP)", doseModels.runFromPredictors, None),
                 ("AUC (C-statistic)", sklearnMetrics.roc_auc_score, None),
                 ("ROC curve", sklearnMetrics.roc_curve, None),
                 ("Calibration-in-the-large, calibration slope", sm.GLM, None),
                 ("O:E", metrics.logisticCalibration, "numpy"),
                 ("Brier score", sklearnMetrics.brier_score_loss, None),
                 ("Calibration groups", metrics.calibrationBins, "numpy"),
                 ("95% confidence intervals", metrics.bootstrap, "numpy")],
    "cox": [("Linear predictor", doseModels.runFromPredictors, None),
            ("Harrell's C", sksurvMetrics.concordance_index_censored, None),
            ("Calibration slope", PHReg, None),
            ("Time-dependent AUC", sksurvMetrics.cumulative_dynamic_auc, None),
            ("Time-dependent ROC curve", metrics.timeROC, "numpy"),
            ("Calibration-in-the-large (baseline hazard)", BreslowEstimator, None),
            ("O:E (Kaplan-Meier)", SurvfuncRight, None),
            ("Brier score", sksurvMetrics.brier_score, None),
            ("Calibration groups", metrics.calibrationBins, "numpy"),
            ("95% confidence intervals", metrics.bootstrap, "numpy")],
}
RECALIBRATION_FUNCTIONS = {"logistic": ("Recalibrated intercept", sm.GLM, None),
                           "cox": ("Recalibrated baseline hazard", BreslowEstimator, None)}


def _runSummary(sheet, log):
    """Write the Run summary sheet: software versions, the function behind each metric and the analysis rules.

    Args:
        sheet (_Sheet): the sheet to write to.
        log (dict): the run log.
    """
    software = log["software"]
    sheet.section("Software version")
    sheet.pairs([("Date", log["created"].replace("T", " ")),
                 ("Validate version (pip)", software.get("validate_version"),
                  _commit(software.get("validate_commit"), software.get("validate_user_modified"))),
                 ("pyCERR version (pip)", software.get("pycerr_version"),
                  _commit(software.get("pycerr_commit"), software.get("pycerr_user_modified"))),
                 ("Python version", software.get("python")),
                 ("Dosimetric model", log["model"]["name"], f"SHA-256 {log['model']['file_sha256']}"),
                 ("Predictor CSV", log["dataset"], f"SHA-256 {log['input_data']['sha256']}")])

    sheet.section("Output metrics")
    sheet.table(["Metric", "Python package (version)", "Function"],
                [[name, _package(function, library, software), _functionName(function)]
                 for name, function, library in _metricFunctions(log)]
                + [[f["metric"], _packageText(f["package"], software), f["function"]]
                   for f in log["tool"]["data_functions"]])

    sheet.section("Analysis rules")
    sheet.pairs([(name.replace("_", " ").capitalize(), text) for name, text in log["analysis_rules"].items()])


def _metricFunctions(log):
    """The functions behind a run's metrics.

    Args:
        log (dict): the run log.

    Returns:
        list of tuple: (metric, function, library), as in METRIC_FUNCTIONS.
    """
    kind = log["tool"]["model_kind"]
    recalibration = [RECALIBRATION_FUNCTIONS[kind]] if log.get("recalibration") else []
    return METRIC_FUNCTIONS[kind] + recalibration


def _package(function, library, software):
    """The package a metric's function comes from, with its version.

    Args:
        function (callable): the function or class.
        library (str or None): import name of the package to show; None uses the function's own.
        software (dict): the run log's software versions.

    Returns:
        str: e.g. "scikit-learn 1.5.0".
    """
    return _packageText(library or function.__module__.split(".")[0], software)


def _packageText(importName, software):
    """A package's display name and version.

    Args:
        importName (str): the package's import name (a key of DISTRIBUTIONS).
        software (dict): the run log's software versions.

    Returns:
        str: e.g. "scikit-learn 1.5.0".
    """
    distribution = DISTRIBUTIONS[importName]
    return f"{PACKAGES[distribution]} {software.get(f'{distribution}_version')}"


def _functionName(function):
    """Shortest public import path of a function or class, e.g. sklearn.metrics.roc_auc_score.

    Args:
        function (callable): the function or class.

    Returns:
        str: the import path.
    """
    parts = function.__module__.split(".")
    for end in range(1, len(parts) + 1):
        module = ".".join(parts[:end])
        if getattr(importlib.import_module(module), function.__qualname__, None) is function:
            return f"{module}.{function.__qualname__}"
    return f"{function.__module__}.{function.__qualname__}"


def _commit(commit, modified):
    """A git commit as shown in the Run summary.

    Args:
        commit (str or None): the commit's hash.
        modified (bool or None): True if the code had uncommitted changes.

    Returns:
        str: "commit <first 12 characters>", noting uncommitted changes; None if there's no commit.
    """
    if not commit:
        return None
    return f"commit {commit[:12]}" + (" (uncommitted changes)" if modified else "")


# ---------------------------------------------------------------- internal

def _predictedOutcomes(sheet, log):
    """Write the Predicted outcomes sheet: one row per analysed patient.

    Args:
        sheet (_Sheet): the sheet to write to.
        log (dict): the run log.
    """
    predictions = log["_predictions"]
    sheet.section("Predicted outcomes")
    sheet.note("Patient-level data: do not share this workbook. Keep it at the site.")
    sheet.row += 1
    columns = list(predictions)
    sheet.table(columns, [list(row) for row in zip(*(predictions[c] for c in columns))])
