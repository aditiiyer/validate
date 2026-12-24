"""Comparisons of a cohort and its results: with a reference population (data QA), the data's
sanity checks, and model performance against the published values; plus the point estimates and
bootstrap CIs of a logistic model and the summary table.

The tool's data dictionary is passed as `spec`, an object with:
    ID, VARIABLES ({name: (definition, unit, kind, allowed values, group)}), NON_NEGATIVE, PERCENT,
    PERCENT_CHECK, NON_NEGATIVE_RULE, AGE_COLUMN, AGE_RANGE, EXCLUSIVE ({"name", "columns", "rule"}),
    OUTCOME_GROUP (the binary outcome a reference value can be split by), ALL, YES, yesNo(values),
    DERIVED_STATISTICS ({statistic: (columns, function(df) -> values)}).
"""

import numpy as np
import pandas as pd

from validate.evaluation import metrics

TOLERANCE_SD = 0.2           # provisional: one limit for every field, until the document lists its own
TOLERANCE_TEXT = (f"Comparison to reference cohort: Characteristics (Mean (std dev)) with standard difference "
                  f"exceeding {TOLERANCE_SD} (provisional)")
DISCRIMINATION_BANDS = (0.05, 0.10)    # acceptable |local - published| AUC/C
SLOPE_RANGE = (0.8, 1.2)               # acceptable calibration slope
SUMMARY_COLUMNS = ["Model", "Population", "N", "Events", "Discrimination",
                   "Calibration-in-the-large / O:E", "Calibration slope", "Brier score"]


# ---------------------------------------------------------------- comparison with the reference

def ofCohort(df, cohort):
    """The patients of the same kind as a reference cohort.

    Args:
        df (pandas.DataFrame): the site's data, one row per patient.
        cohort (dict): the reference cohort; its "column" and "value" select the patients.

    Returns:
        pandas.DataFrame: the patients' rows; none if the column is absent.
    """
    if cohort["column"] not in df:
        return df.iloc[:0]
    return df[df[cohort["column"]].astype(str).str.strip().str.lower() == cohort["value"]]


def _fieldValues(siteDf, spec, cohorts):
    """(cohort name, field, group, reference, the site's values) of each reference value. Percentages are
    compared on 1/0 values. Cohorts with no patients are left out; the values are None if a column is absent.

    Args:
        siteDf (pandas.DataFrame): the site's data, one row per patient.
        spec: the tool's data dictionary (see the module docstring).
        cohorts (list of dict): the reference cohorts.

    Yields:
        tuple: (cohort name, field, group, reference, values). The reference is a percentage, or (mean, SD).
    """
    for cohort in cohorts:
        patientsDf = ofCohort(siteDf, cohort)
        if patientsDf.empty:
            continue
        for field in cohort["fields"]:
            _, column, statistic, references = field
            values = _values(patientsDf, spec, column, statistic)
            for group, value in references.items():
                yield cohort["name"], field, group, value, _inGroup(values, patientsDf, spec, group)


def _values(df, spec, column, statistic):
    """A field's value for each patient, in the form its statistic is compared in.

    Args:
        df (pandas.DataFrame): the patients' data.
        spec: the tool's data dictionary (see the module docstring).
        column (str): the field's CSV column.
        statistic (str): the reference statistic, e.g. "% Yes", "% <level>", "ln mean" or one of
            spec.DERIVED_STATISTICS.

    Returns:
        pandas.Series: the values (1/0 for percentages, logarithms for "ln mean"), or None if a column is absent.
    """
    if statistic in spec.DERIVED_STATISTICS:
        columns, derive = spec.DERIVED_STATISTICS[statistic]
        return derive(df) if set(columns) <= set(df.columns) else None
    if column not in df.columns:
        return None
    if statistic == "% Yes":
        return spec.yesNo(df[column])
    if statistic.startswith("% "):
        levels = df[column].astype(str).str.strip().str.lower()
        return (levels == statistic[2:].lower()).astype(float).where(df[column].notna())
    values = pd.to_numeric(df[column], errors="coerce")
    return np.log(values.where(values > 0)) if statistic == "ln mean" else values


def _inGroup(values, df, spec, group):
    """The non-blank values of the patients in an outcome group.

    Args:
        values (pandas.Series or None): one value per patient.
        df (pandas.DataFrame): the patients' data.
        spec: the tool's data dictionary (see the module docstring).
        group (str): spec.ALL for every patient, else the value of spec.OUTCOME_GROUP to select.

    Returns:
        pandas.Series: the values, or None if there are none to select from or the outcome's column is absent.
    """
    if values is None or group == spec.ALL:
        return values if values is None else values.dropna()
    if spec.OUTCOME_GROUP not in df:
        return None
    return values[spec.yesNo(df[spec.OUTCOME_GROUP]) == (group == spec.YES)].dropna()


def compare(df, spec, cohorts):
    """One row per reference value of the cohorts: the site's value, and an alert if it's beyond the
    tolerance. "site" and "difference_sd" are None with fewer than 2 patients.

    Args:
        df (pandas.DataFrame): the site's data, one row per patient.
        spec: the tool's data dictionary (see the module docstring).
        cohorts (list of dict): the reference cohorts.

    Returns:
        list of dict: the rows, with keys "cohort", "ril_g3" (the outcome group), "field", "column", "statistic",
        "provided", "n", "site", "reference", "difference_sd" and "alert".
    """
    rows = []
    for cohort, (field, column, statistic, _), group, ref, values in _fieldValues(df, spec, cohorts):
        isPercent = statistic.startswith("%")
        n = 0 if values is None else len(values)
        site, difference = None, None
        if n >= 2:
            mean, sd = float(values.mean()), float(values.std())
            if isPercent:
                site = f"{100 * mean:.1f}%"
                difference = _difference(mean, np.sqrt(mean * (1 - mean)), ref / 100,
                                         np.sqrt(ref / 100 * (1 - ref / 100)))
            else:
                site = _meanSD(mean, sd)
                difference = _difference(mean, sd, *ref)
        rows.append({"cohort": cohort, "ril_g3": group, "field": field, "column": column, "statistic": statistic,
                     "provided": values is not None, "n": n, "site": site,
                     "reference": f"{ref:.1f}%" if isPercent else _meanSD(*ref), "difference_sd": difference,
                     "alert": difference is not None and abs(difference) > TOLERANCE_SD})
    return rows


def _meanSD(mean, sd):
    """A mean and SD as text.

    Args:
        mean (float): the mean.
        sd (float): the standard deviation.

    Returns:
        str: "<mean> (<SD>)", to 1 decimal place.
    """
    return f"{mean:.1f} ({sd:.1f})"


def _difference(mean, sd, refMean, refSD):
    """Site - reference, over the root mean square of their SDs.

    Args:
        mean (float): the site's mean.
        sd (float): the site's SD.
        refMean (float): the reference mean.
        refSD (float): the reference SD.

    Returns:
        float: the standardized difference.
    """
    return float((mean - refMean) / np.sqrt((sd ** 2 + refSD ** 2) / 2))


def distributions(df, spec, cohorts):
    """The site's values and the reference mean and SD of each numeric field with at least 2 patients.

    Args:
        df (pandas.DataFrame): the site's data, one row per patient.
        spec: the tool's data dictionary (see the module docstring).
        cohorts (list of dict): the reference cohorts.

    Returns:
        list of dict: one per field and group, with keys "cohort", "ril_g3" (the outcome group), "field",
        "values", "mean" and "sd".
    """
    return [{"cohort": cohort, "ril_g3": group, "field": field, "values": values, "mean": ref[0], "sd": ref[1]}
            for cohort, (field, _, statistic, _), group, ref, values in _fieldValues(df, spec, cohorts)
            if not statistic.startswith("%") and values is not None and len(values) >= 2]


# ---------------------------------------------------------------- sanity checks

NUMERIC, NEGATIVE = "Numeric fields", "Negative values"
YES_NO, CODED = "Yes/No fields", "Coded fields"


def invalidValues(spec, name, present):
    """{check: boolean Series} for the checks that apply to a variable's non-blank values. The percentage
    check is named spec.PERCENT_CHECK.

    Args:
        spec: the tool's data dictionary (see the module docstring).
        name (str): the variable (a key of spec.VARIABLES).
        present (pandas.Series): its non-blank values.

    Returns:
        dict: {check: boolean Series, True where the value is invalid}.
    """
    _, _, kind, allowed, *_ = spec.VARIABLES[name]
    if kind == "numeric":
        values = pd.to_numeric(present, errors="coerce")
        invalid = {NUMERIC: values.isna()}
        if name in spec.NON_NEGATIVE:
            invalid[NEGATIVE] = values < 0
        if name in spec.PERCENT:
            invalid[spec.PERCENT_CHECK] = values.notna() & ~values.between(0, 100)
        return invalid
    if kind == "yesno":
        return {YES_NO: spec.yesNo(present).isna()}
    if kind == "category":
        return {CODED: ~present.astype(str).str.strip().str.lower().isin([value.lower() for value in allowed])}
    return {}


def sanityChecks(df, spec, required, eligible):
    """The data dictionary's sanity checks, on every row of the CSV: [{"check", "rule", "provided",
    "violations"}].

    Args:
        df (pandas.DataFrame): the CSV's data, one row per patient.
        spec: the tool's data dictionary (see the module docstring).
        required (list of str): the data dictionary's required variables for the model.
        eligible (int): number of eligible patients.

    Returns:
        list of dict: one per check. "provided" is False if the check's column is absent; "violations" is
        empty if there are none.
    """
    percentCheck = spec.PERCENT_CHECK
    invalid = {check: [] for check in (NUMERIC, NEGATIVE, percentCheck, YES_NO, CODED)}
    for name in spec.VARIABLES:
        if name in df:
            for check, wrong in invalidValues(spec, name, df[name].dropna()).items():
                if wrong.any():
                    invalid[check].append(f"{name}: {int(wrong.sum())} value(s)")
    missing = [name for name in required if name not in df]
    ids = df[spec.ID] if spec.ID in df else None
    idProblems = [] if ids is None else [
        f"{n} {problem}" for n, problem in ((int(ids.dropna().duplicated().sum()), "duplicate(s)"),
                                            (int(ids.isna().sum()), "blank(s)")) if n]
    low, high = spec.AGE_RANGE
    age = pd.to_numeric(df[spec.AGE_COLUMN], errors="coerce").dropna() if spec.AGE_COLUMN in df else None
    outside = 0 if age is None else int((~age.between(low, high)).sum())
    percents = {name: pd.to_numeric(df[name], errors="coerce").dropna() for name in sorted(spec.PERCENT) if name in df}
    fractions = [f"{name}: every value is between 0 and 1" for name, values in percents.items()
                 if len(values) and values.between(0, 1).all()]
    exclusive = spec.EXCLUSIVE
    haveExclusive = set(exclusive["columns"]) <= set(df.columns)
    both = int(np.logical_and.reduce([spec.yesNo(df[column]) == 1 for column in exclusive["columns"]]).sum()) \
        if haveExclusive else 0

    def result(check, rule, violations, provided=True):
        """One check's entry, with its violations joined into one text."""
        return {"check": check, "rule": rule, "provided": provided, "violations": "; ".join(violations)}

    return [
        result("Required variables", "Every required variable of the data dictionary is in the CSV",
               [f"Missing: {', '.join(missing)}"] if missing else []),
        result(spec.ID, "No duplicates, no blanks", idProblems, ids is not None),
        result(NUMERIC, "Every non-blank value is a number", invalid[NUMERIC]),
        result(NEGATIVE, spec.NON_NEGATIVE_RULE, invalid[NEGATIVE]),
        result(percentCheck, "0 to 100%", invalid[percentCheck], bool(percents)),
        result(YES_NO, "Yes or No (1/0 accepted)", invalid[YES_NO]),
        result(CODED, "Only the data dictionary's values", invalid[CODED]),
        result("Population", "At least 1 eligible patient", [] if eligible else ["No eligible patients"]),
        result("Age", f"{low} to {high} years", [f"{outside} patient(s) outside"] if outside else [], age is not None),
        result(f"{percentCheck} entered as a fraction", f"{percentCheck} is a percentage, not a fraction (0 to 1)",
               fractions, bool(percents)),
        result(exclusive["name"], exclusive["rule"], [f"{both} patient(s)"] if both else [], haveExclusive),
    ]


# ---------------------------------------------------------------- point estimates and CIs

def logisticResults(y, lp, p):
    """({"metrics": ...}, plot data) of a logistic model with linear predictor lp and predicted risk p.
    CIs are filled in by addBootstrapCIs.

    Args:
        y (numpy.ndarray): binary outcomes.
        lp (numpy.ndarray): linear predictors.
        p (numpy.ndarray): predicted risks.

    Returns:
        tuple: (results, plot data). The plot data are {"roc", "bins", "risks", "boundaries"}, each keyed by
        horizon (None for a logistic model).
    """
    aucValue, aucSE = metrics.auc(y, p)
    brierValue, brierSE = metrics.brier(y, p)
    cal = metrics.logisticCalibration(y, lp)
    bins = metrics.calibrationBins(p, lambda g: y[g].mean())
    result = {"n": int(len(y)), "events": int(y.sum()),
              "discrimination": {"auc": aucValue, "auc_se": aucSE, "auc_ci": None},
              "calibration": {"citl": cal["citl"], "citl_se": cal["citl_se"], "citl_ci": None,
                              "slope": cal["slope"], "slope_se": cal["slope_se"], "slope_ci": None,
                              "oe": cal["oe"], "oe_log_se": cal["oe_log_se"], "oe_ci": None},
              "brier": {"value": brierValue, "se": brierSE, "ci": None},
              "calibration_bins": bins}
    plot = {"roc": {None: metrics.rocCurve(y, p)}, "bins": {None: bins},
            "risks": {None: p}, "boundaries": {None: metrics.groupBoundaries(p)}}
    return {"metrics": result}, plot


def addBootstrapCIs(results, recalibration, boot):
    """Fill in the CIs (and bootstrap SEs) of results and recalibration from metrics.bootstrap output.

    Args:
        results (dict): {"metrics": ...} (see logisticResults); changed in place.
        recalibration (dict or None): the recalibration results; changed in place.
        boot (dict): {statistic: {"se", "ci"}} (see metrics.bootstrap).
    """
    m = results["metrics"]

    def ci(name):
        """A statistic's CI, or [None, None] if it wasn't bootstrapped."""
        return boot.get(name, {}).get("ci", [None, None])

    if "auc" in m["discrimination"]:
        m["discrimination"]["auc_ci"] = ci("auc")
        m["calibration"].update(citl_ci=ci("citl"), slope_ci=ci("slope"), oe_ci=ci("oe"))
        m["brier"]["ci"] = ci("brier")
        if recalibration:
            published = recalibration["published_intercept"]
            recalibration["intercept_shift_ci"] = ci("intercept_shift")
            if published is not None and None not in ci("intercept_shift"):
                recalibration["recalibrated_intercept_ci"] = [published + b for b in ci("intercept_shift")]
        return
    m["discrimination"].update(harrell_c_se=boot["harrell_c"]["se"], harrell_c_ci=ci("harrell_c"))
    m["calibration"]["slope_ci"] = ci("slope")
    for horizon, h in m["horizons_months"].items():
        if h["supported"]:
            h.update(time_auc_se=boot[f"{horizon}/time_auc"]["se"], time_auc_ci=ci(f"{horizon}/time_auc"))
        if h.get("citl_ci", False) is None:
            h.update(citl_ci=ci(f"{horizon}/citl"), oe_ci=ci(f"{horizon}/oe"), brier_ci=ci(f"{horizon}/brier"))
    if recalibration:
        for horizon, entry in recalibration["baseline_hazard_by_month"].items():
            if entry["recalibrated"] is not None:
                entry["ci"] = ci(f"{horizon}/baseline")


# ---------------------------------------------------------------- comparison with published and summary

def compareWithPublished(log, published):
    """Discrimination against the published value (DISCRIMINATION_BANDS) and slope against SLOPE_RANGE.

    Args:
        log (dict): the run log.
        published (dict): {"discrimination": AUC/C or None, "source": text}.

    Returns:
        dict: the local and published values, their difference and the discrimination flag, and whether the
        slope is within range.
    """
    m = log["metrics"]
    local = m["discrimination"].get("auc", m["discrimination"].get("harrell_c"))
    slope = m["calibration"]["slope"]
    out = {"published_discrimination": published["discrimination"],
           "published_source": published["source"],
           "local_discrimination": local,
           "local_discrimination_ci": m["discrimination"].get("auc_ci", m["discrimination"].get("harrell_c_ci")),
           "slope": slope,
           "slope_ci": m["calibration"]["slope_ci"],
           "slope_within_range": bool(SLOPE_RANGE[0] <= slope <= SLOPE_RANGE[1]),
           "slope_range": list(SLOPE_RANGE),
           "discrimination_bands": list(DISCRIMINATION_BANDS)}
    if published["discrimination"] is None or local is None or not np.isfinite(local):
        out.update(difference=None, discrimination_flag="no published value")
    else:
        diff = local - published["discrimination"]
        low, high = DISCRIMINATION_BANDS
        flag = (f"within {low}" if abs(diff) <= low else
                f"within {high}" if abs(diff) <= high else f"outside {high}")
        out.update(difference=float(diff), discrimination_flag=flag)
    return out


def formatEstimate(value, ci=None, digits=3):
    """"0.563 (0.487–0.637)"; "to" instead of the dash when a bound is negative.

    Args:
        value (float or None): the estimate.
        ci (sequence or None): its CI, [lower, upper].
        digits (int): decimal places.

    Returns:
        str: the text, without the CI if there is none; "-" if there's no estimate.
    """
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"

    def rounded(x):
        """x to the decimal places shown."""
        return round(x, digits) + 0.0      # -0.0 -> 0.0

    text = f"{rounded(value):.{digits}f}"
    if ci is None or None in ci:
        return text
    lo, hi = rounded(ci[0]), rounded(ci[1])
    joiner = " to " if min(lo, hi) < 0 else "–"
    return f"{text} ({lo:.{digits}f}{joiner}{hi:.{digits}f})"


def summaryRows(log, populationValues):
    """Summary table rows: one for a logistic model, one per horizon for a Cox model.

    Args:
        log (dict): the run log.
        populationValues (list of str): the values that select the model's population.

    Returns:
        list of dict: the rows, keyed by SUMMARY_COLUMNS.
    """
    m, key = log["metrics"], log["model"]["key"]
    if log.get("recalibration"):
        key += " recalibrated"
    population = f"{log['center_id']}, {'/'.join(populationValues)}"
    if log["subpopulation"].get("column"):
        population += f"; {log['subpopulation']['description']}"
    cal = m["calibration"]
    slope = formatEstimate(cal["slope"], cal["slope_ci"])
    if "auc" in m["discrimination"]:
        return [{"Model": key, "Population": population, "N": m["n"], "Events": m["events"],
                 "Discrimination": "AUC " + formatEstimate(m["discrimination"]["auc"], m["discrimination"]["auc_ci"]),
                 "Calibration-in-the-large / O:E":
                     f"{formatEstimate(cal['citl'], cal['citl_ci'])} / {formatEstimate(cal['oe'], cal['oe_ci'])}",
                 "Calibration slope": slope, "Brier score": formatEstimate(m["brier"]["value"], m["brier"]["ci"])}]
    c = "C " + formatEstimate(m["discrimination"]["harrell_c"], m["discrimination"]["harrell_c_ci"])
    rows = []
    for horizon, h in m["horizons_months"].items():
        row = {"Model": f"{key} at {horizon} mo", "Population": population, "N": m["n"]}
        if h["supported"]:
            row.update({"Events": h["events"],
                        "Discrimination": f"{c}; AUC({horizon} mo) {formatEstimate(h['time_auc'], h['time_auc_ci'])}",
                        "Calibration-in-the-large / O:E": h.get("calibration_note") or
                        f"{formatEstimate(h['citl'], h.get('citl_ci'))} / {formatEstimate(h['oe'], h.get('oe_ci'))}",
                        "Calibration slope": slope, "Brier score": formatEstimate(h["brier"], h.get("brier_ci"))})
        else:
            row.update({"Events": "-", "Discrimination": c, "Calibration-in-the-large / O:E": h["reason"],
                        "Calibration slope": slope, "Brier score": "-"})
        rows.append(row)
    return rows
