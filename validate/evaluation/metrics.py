"""Discrimination, calibration and Brier score for logistic and Cox models.

Inputs are numpy arrays with one entry per patient. Estimates come from scikit-learn,
statsmodels and scikit-survival; standard errors without a library function, the
calibration groups and the bootstrap are computed here.
"""

import numpy as np
import statsmodels.api as sm
from scipy.special import expit
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sksurv.linear_model.coxph import BreslowEstimator
from sksurv.metrics import brier_score, concordance_index_censored, cumulative_dynamic_auc
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight

N_BINS = 10               # calibration groups (deciles of predicted risk)
MIN_BIN_SIZE = 5          # smaller groups are merged into a neighbour
MIN_AT_RISK = 10          # patients followed beyond a horizon for it to be evaluated
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0


# ---------------------------------------------------------------- logistic

def auc(y, p):
    """AUC (sklearn roc_auc_score) and its Hanley-McNeil standard error.

    Args:
        y (numpy.ndarray): binary outcomes.
        p (numpy.ndarray): predicted risks.

    Returns:
        tuple: (AUC, SE); NaN if the outcomes are all the same.
    """
    y = np.asarray(y, bool)
    nPos, nNeg = int(y.sum()), int((~y).sum())
    if nPos == 0 or nNeg == 0:
        return np.nan, np.nan
    a = roc_auc_score(y, p)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (nPos - 1) * (q1 - a * a) + (nNeg - 1) * (q2 - a * a)) / (nPos * nNeg)
    return float(a), float(np.sqrt(max(var, 0)))


def rocCurve(y, p):
    """(false positive rate, true positive rate) over all thresholds (sklearn roc_curve).

    Args:
        y (numpy.ndarray): binary outcomes.
        p (numpy.ndarray): predicted risks.

    Returns:
        tuple: two numpy arrays, one entry per threshold.
    """
    fpr, tpr, _ = roc_curve(np.asarray(y, bool), p, drop_intermediate=False)
    return fpr, tpr


def logisticCalibration(y, lp):
    """Calibration of expit(lp) against binary outcomes y (statsmodels GLM, binomial).

    Args:
        y (numpy.ndarray): binary outcomes.
        lp (numpy.ndarray): linear predictors.

    Returns:
        dict: citl (intercept with lp as offset; ideal 0), slope (ideal 1), oe (observed /
        expected events; ideal 1), with standard errors (oe_log_se is the SE of ln O:E).
    """
    y = np.asarray(y, float)
    citl = sm.GLM(y, np.ones(len(y)), family=sm.families.Binomial(), offset=lp).fit()
    slope = sm.GLM(y, sm.add_constant(lp, has_constant="add"), family=sm.families.Binomial()).fit()
    return {"citl": float(citl.params[0]), "citl_se": float(citl.bse[0]),
            "slope": float(slope.params[1]), "slope_se": float(slope.bse[1]),
            "oe": float(y.sum() / expit(lp).sum()),
            "oe_log_se": float(np.sqrt(1 / y.sum() - 1 / len(y))) if 0 < y.sum() < len(y) else np.nan}


def brier(y, p):
    """Brier score (sklearn brier_score_loss) and its standard error.

    Args:
        y (numpy.ndarray): binary outcomes.
        p (numpy.ndarray): predicted risks.

    Returns:
        tuple: (Brier score, SE).
    """
    sq = (np.asarray(y, float) - p) ** 2
    return float(brier_score_loss(y, p)), float(sq.std(ddof=1) / np.sqrt(len(sq)))


def calibrationGroups(predicted, nBins=N_BINS, minSize=MIN_BIN_SIZE):
    """Index arrays of patients grouped by predicted risk, lowest first; groups smaller
    than minSize are merged into a neighbour.

    Args:
        predicted (numpy.ndarray): predicted risks.
        nBins (int): number of groups before merging.
        minSize (int): smallest group allowed.

    Returns:
        list of numpy.ndarray: the patients' indices in each group.
    """
    order = np.argsort(predicted, kind="stable")
    groups = [g for g in np.array_split(order, min(nBins, len(order))) if len(g)]
    merged = []
    for g in groups:
        if merged and (len(merged[-1]) < minSize or len(g) < minSize):
            merged[-1] = np.concatenate([merged[-1], g])
        else:
            merged.append(g)
    return merged


def calibrationBins(predicted, groupObserved, nBins=N_BINS, minSize=MIN_BIN_SIZE):
    """Calibration-curve points (n, mean_predicted, observed), one per group.

    groupObserved(indices) returns the observed risk of a group.

    Args:
        predicted (numpy.ndarray): predicted risks.
        groupObserved (callable): f(indices), as above.
        nBins (int): number of groups before merging.
        minSize (int): smallest group allowed.

    Returns:
        list of dict: {"n", "mean_predicted", "observed"}, lowest risk first.
    """
    return [{"n": int(len(g)), "mean_predicted": float(np.mean(predicted[g])),
             "observed": float(groupObserved(g))} for g in calibrationGroups(predicted, nBins, minSize)]


def groupBoundaries(predicted, nBins=N_BINS, minSize=MIN_BIN_SIZE):
    """Predicted risks midway between consecutive calibration groups.

    Args:
        predicted (numpy.ndarray): predicted risks.
        nBins (int): number of groups before merging.
        minSize (int): smallest group allowed.

    Returns:
        list[float]: the boundaries, one fewer than the groups.
    """
    groups = calibrationGroups(predicted, nBins, minSize)
    return [float((predicted[a].max() + predicted[b].min()) / 2) for a, b in zip(groups, groups[1:])]


# ---------------------------------------------------------------- survival

def _survfunc(time, event):
    """(event times, Kaplan-Meier survival, Greenwood SE) from statsmodels SurvfuncRight.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.

    Returns:
        tuple: three numpy arrays, one entry per event time; empty if there are no events.
    """
    if not np.any(event == 1):
        return np.array([]), np.array([]), np.array([])
    sf = SurvfuncRight(time, event)
    return sf.surv_times, sf.surv_prob, sf.surv_prob_se


def kaplanMeier(time, event):
    """f(t) -> Kaplan-Meier survival at t.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.

    Returns:
        callable: f(t), for a time or an array of times.
    """
    eventTimes, surv, _ = _survfunc(time, event)
    surv = np.r_[1.0, surv]

    def at(t):
        """Kaplan-Meier survival at t."""
        return surv[np.searchsorted(eventTimes, t, side="right")]
    return at


def greenwoodSE(time, event, t):
    """Greenwood standard error of the Kaplan-Meier survival at t.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        t (float): the time to evaluate at.

    Returns:
        float: the standard error; 0 before the first event.
    """
    eventTimes, _, se = _survfunc(time, event)
    i = np.searchsorted(eventTimes, t, side="right")
    return float(se[i - 1]) if i else 0.0


def harrellC(time, event, risk):
    """Harrell's C (scikit-survival concordance_index_censored; ties in risk count 1/2).

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risk (numpy.ndarray): risk scores; higher means an earlier event.

    Returns:
        float: Harrell's C.
    """
    return float(concordance_index_censored(np.asarray(event, bool), time, risk)[0])


def _surv(time, event):
    """Follow-up as the structured array scikit-survival takes.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.

    Returns:
        numpy.ndarray: one (event, time) entry per patient.
    """
    return Surv.from_arrays(np.asarray(event, bool), time)


def _ipcwCases(time, event, horizon):
    """Cases (died by the horizon), controls (alive after it), the cases' inverse
    probability of censoring weights and the censoring survival at the horizon
    (scikit-survival CensoringDistributionEstimator).

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        horizon (float): the horizon, in the units of time.

    Returns:
        tuple: (cases, controls, weights, censoring survival); boolean arrays, an array that is 0 for patients
        who aren't cases, and a float.
    """
    censoring = CensoringDistributionEstimator().fit(_surv(time, event))
    case = (time <= horizon) & (event == 1)
    control = time > horizon
    g = censoring.predict_proba(time)
    w = np.where(case, 1 / np.maximum(np.where(case, g, 1.0), 1e-12), 0.0)
    return case, control, w, float(censoring.predict_proba(np.array([horizon]))[0])


def timeAUC(time, event, risk, horizon):
    """Cumulative/dynamic AUC at the horizon, IPCW (scikit-survival cumulative_dynamic_auc).

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risk (numpy.ndarray): risk scores.
        horizon (float): the horizon, in the units of time.

    Returns:
        float: the AUC, or NaN (see timeAUCs).
    """
    return float(timeAUCs(time, event, risk, [horizon])[0])


def timeAUCs(time, event, risk, horizons):
    """timeAUC at each horizon, in one cumulative_dynamic_auc call; NaN where a horizon has
    no cases or no controls.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risk (numpy.ndarray): risk scores.
        horizons (sequence of float): the horizons, in the units of time.

    Returns:
        numpy.ndarray: one AUC per horizon.
    """
    horizons = np.asarray(horizons, float)
    valid = np.array([np.any((time <= h) & (event == 1)) and np.any(time > h) for h in horizons], bool)
    out = np.full(len(horizons), np.nan)
    if valid.any():
        survival = _surv(time, event)
        out[valid] = cumulative_dynamic_auc(survival, survival, risk, horizons[valid])[0]
    return out


def timeROC(time, event, risk, horizon):
    """(false positive rate, true positive rate) of the cumulative/dynamic ROC at the horizon,
    with the censoring weights of timeAUC.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risk (numpy.ndarray): risk scores.
        horizon (float): the horizon, in the units of time.

    Returns:
        tuple: two numpy arrays, one entry per threshold; empty if there are no cases or no controls.
    """
    case, control, w, _ = _ipcwCases(time, event, horizon)
    if not case.any() or not control.any():
        return np.array([]), np.array([])
    thresholds = np.r_[np.inf, np.unique(risk)[::-1]]
    tpr = np.array([w[case & (risk >= c)].sum() / w[case].sum() for c in thresholds])
    fpr = np.array([(risk[control] >= c).mean() for c in thresholds])
    return fpr, tpr


def brierAt(time, event, risk, horizon):
    """IPCW Brier score at the horizon (scikit-survival brier_score) and its standard error.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risk (numpy.ndarray): predicted risk of the event by the horizon.
        horizon (float): the horizon, in the units of time.

    Returns:
        tuple: (Brier score, SE).
    """
    value = float(brierScores(time, event, risk[:, None], [horizon])[0])
    case, control, w, gHorizon = _ipcwCases(time, event, horizon)
    contrib = np.where(case, (1 - risk) ** 2 * w, 0.0)
    contrib = contrib + np.where(control, risk ** 2 / max(gHorizon, 1e-12), 0.0)
    return value, float(contrib.std(ddof=1) / np.sqrt(len(contrib)))


def brierScores(time, event, risks, horizons):
    """IPCW Brier score at each horizon, in one scikit-survival brier_score call.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        risks (numpy.ndarray): (patients, horizons) predicted risk of death by each horizon.
        horizons (sequence of float): the horizons, in the units of time.

    Returns:
        numpy.ndarray: one Brier score per horizon.
    """
    survival = _surv(time, event)
    return brier_score(survival, survival, 1 - risks, horizons)[1]


def coxSlope(time, event, lp):
    """Calibration slope: the Cox coefficient of lp (statsmodels PHReg, Breslow ties). Returns (slope, se).

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        lp (numpy.ndarray): linear predictors.

    Returns:
        tuple: (slope, SE).
    """
    fit = PHReg(time, np.asarray(lp)[:, None], status=event, ties="breslow").fit()
    return float(fit.params[0]), float(fit.bse[0])


def breslowBaseline(time, event, lp, horizon):
    """Breslow baseline cumulative hazard at the horizon with lp fixed (scikit-survival
    BreslowEstimator), and its SE.

    Args:
        time (numpy.ndarray): follow-up times.
        event (numpy.ndarray): 1 if the event occurred, 0 if censored.
        lp (numpy.ndarray): linear predictors.
        horizon (float): the horizon, in the units of time.

    Returns:
        tuple: (cumulative hazard, SE).
    """
    value = BreslowEstimator().fit(lp, np.asarray(event, bool), time).cum_baseline_hazard_(horizon)
    eventTimes, deaths = np.unique(time[(event == 1) & (time <= horizon)], return_counts=True)
    riskSums = np.array([np.exp(lp[time >= t]).sum() for t in eventTimes])
    return float(value), float(np.sqrt(np.sum(deaths / riskSums ** 2)))


def supportedByFollowUp(time, horizon):
    """True when at least MIN_AT_RISK patients are followed beyond the horizon.

    Args:
        time (numpy.ndarray): follow-up times.
        horizon (float): the horizon, in the units of time.

    Returns:
        bool: whether the horizon can be evaluated.
    """
    return int(np.sum(time > horizon)) >= MIN_AT_RISK


def bootstrap(statistics, n, nBoot=None, seed=BOOTSTRAP_SEED):
    """Bootstrap over patients: {name: {"se", "ci": [2.5th, 97.5th percentile]}} for each
    value of statistics(indices). Resamples where a value can't be computed are skipped.

    Args:
        statistics (callable): f(indices) -> {name: value} for one resample of the patients.
        n (int): number of patients.
        nBoot (int): number of resamples; None uses N_BOOTSTRAP.
        seed (int): random seed.

    Returns:
        dict: {name: {"se", "ci"}}; NaN and [None, None] with fewer than 2 finite values.
    """
    rng = np.random.default_rng(seed)
    draws = {}
    with np.errstate(all="ignore"):
        for _ in range(N_BOOTSTRAP if nBoot is None else nBoot):
            try:
                values = statistics(rng.integers(0, n, n))
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                continue
            for name, value in values.items():
                draws.setdefault(name, []).append(value)
    out = {}
    for name, values in draws.items():
        values = np.asarray(values, float)
        values = values[np.isfinite(values)]
        if len(values) < 2:
            out[name] = {"se": np.nan, "ci": [None, None]}
        else:
            out[name] = {"se": float(np.std(values, ddof=1)),
                         "ci": [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]}
    return out
