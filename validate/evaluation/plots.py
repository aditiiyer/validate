"""Result plots (calibration, discrimination, comparison with published) drawn into a matplotlib
figure, for the screen and for export (data_io.export_plots).

Colors, each with one meaning in every plot:
    deep blue #046C9A   the model (calibration curve, ROC, acceptable range)
    red #C2361C         the local estimate
    ochre #D69C4E       the predicted-risk histogram only
"""

import numpy as np

from validate.evaluation import comparison

PLOTS = ["Calibration", "Discrimination", "Comparison with published"]
COLORS = {"surface": "#f7f5ef", "frame": "#6f7a7a", "text": "#1f1e1b", "text_secondary": "#57534a",
          "grid": "#e6e3da", "axis": "#c4c0b5", "series": "#046C9A", "contrast": "#C2361C",
          "reference": "#6f6b62", "boundary": "#aaa69b",
          "histogram": "#D69C4E"}


# ---------------------------------------------------------------- drawing

def draw(figure, log, plot, horizon=None, colors=COLORS):
    """Draw one plot (a name in PLOTS) of a run's results into figure.

    Args:
        figure (matplotlib.figure.Figure): the figure, cleared first.
        log (dict): the run log (see data_io.export_results).
        plot (str): the plot's name.
        horizon (int): months, for Cox models.
        colors (dict): {role: color}, with the keys of COLORS.
    """
    figure.clear()
    figure.set_facecolor(colors["surface"])
    ax = figure.add_subplot(111)
    _styleAxes(ax, colors)
    if plot == "Calibration":
        _calibration(ax, log, horizon, colors)
    elif plot == "Discrimination":
        _discrimination(ax, log, horizon, colors)
    else:
        _comparison(ax, log, colors)
    figure.tight_layout()


def _styleAxes(ax, c):
    """Apply the colors, grid and visible axis lines.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        c (dict): the colors (see COLORS).
    """
    ax.set_facecolor(c["surface"])
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(c["axis"])
    ax.tick_params(colors=c["text_secondary"], labelcolor=c["text_secondary"])
    ax.grid(color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(c["text"])
    ax.yaxis.label.set_color(c["text"])
    ax.title.set_color(c["text"])


def _legend(ax, c, **kwargs):
    """Add the legend.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        c (dict): the colors (see COLORS).
        **kwargs: passed to Axes.legend, e.g. loc.
    """
    ax.legend(facecolor=c["surface"], edgecolor=c["grid"], labelcolor=c["text"], framealpha=0.95, **kwargs)


def _noData(ax, c, text):
    """Show a message in place of a plot.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        c (dict): the colors (see COLORS).
        text (str): the message.
    """
    ax.text(0.5, 0.5, text, ha="center", va="center", color=c["text_secondary"], transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def _calibration(ax, log, horizon, c):
    """Draw the observed against the predicted risk of each risk group, over the distribution of predicted
    risks; a message if there's no calibration at the horizon.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        log (dict): the run log.
        horizon (int or None): months, for Cox models.
        c (dict): the colors (see COLORS).
    """
    bins = log["_plot"]["bins"].get(horizon)
    if not bins:
        entry = log["metrics"]["horizons_months"][horizon]
        _noData(ax, c, f"No calibration at {horizon} months: "
                       f"{entry.get('calibration_note') or entry.get('reason', 'not supported')}.")
        return
    pred = [b["mean_predicted"] for b in bins]
    obs = [b["observed"] for b in bins]
    risks = log["_plot"]["risks"][horizon]
    top = min(max(float(np.max(risks)), max(obs), 0.05) * 1.05, 1.0)
    # Distribution of predicted risk along the bottom (tallest bar = 12% of the axis)
    counts, edges = np.histogram(risks, bins=40, range=(0, top))
    ax.bar(edges[:-1], counts / max(counts.max(), 1) * 0.12 * top, width=np.diff(edges),
           align="edge", color=c["histogram"], lw=0, label="Predicted risks")
    for i, boundary in enumerate(log["_plot"]["boundaries"][horizon]):
        ax.axvline(boundary, color=c["boundary"], lw=1, ls=":", label="Risk group boundary" if i == 0 else None)
    ax.plot([0, top], [0, top], ls="--", color=c["reference"], lw=1.2, label="Ideal")
    ax.plot(pred, obs, "-o", color=c["series"], lw=2, ms=8, mec=c["surface"], mew=1.5,
            label="Observed by risk group")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    what = log["tool"]["outcome_label"] if horizon is None else f"death by {horizon} months"
    ax.set_xlabel(f"Predicted probability of {what}")
    ax.set_ylabel("Observed proportion" if horizon is None else "Observed (Kaplan-Meier)")
    ax.set_title("Calibration" if horizon is None else f"Calibration at {horizon} months")
    _legend(ax, c, loc="upper left")


def _discrimination(ax, log, horizon, c):
    """Draw the ROC curve; a message if there's none at the horizon.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        log (dict): the run log.
        horizon (int or None): months, for Cox models.
        c (dict): the colors (see COLORS).
    """
    fpr, tpr = log["_plot"]["roc"].get(horizon, (np.array([]), np.array([])))
    if len(fpr) == 0:
        _noData(ax, c, f"No ROC at {horizon} months (not supported).")
        return
    m = log["metrics"]
    if horizon is None:
        title = f"ROC: AUC {comparison.formatEstimate(m['discrimination']['auc'], m['discrimination']['auc_ci'])}"
    else:
        h = m["horizons_months"][horizon]
        title = (f"Time-dependent ROC at {horizon} months: "
                 f"AUC {comparison.formatEstimate(h['time_auc'], h['time_auc_ci'])}")
    ax.plot([0, 1], [0, 1], ls="--", color=c["reference"], lw=1.2, label="Chance")
    ax.plot(fpr, tpr, color=c["series"], lw=2, label="Model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(title)
    _legend(ax, c, loc="lower right")


def _comparison(ax, log, c):
    """Draw the local discrimination and calibration slope against the published or ideal values and their
    acceptable ranges.

    Args:
        ax (matplotlib.axes.Axes): the axes.
        log (dict): the run log.
        c (dict): the colors (see COLORS).
    """
    cmp = log["comparison_with_published"]
    low, high = cmp["discrimination_bands"]
    sLow, sHigh = cmp["slope_range"]
    labels, values, cis, refs, bands = [], [], [], [], []
    if cmp["published_discrimination"] is not None:
        labels.append("Discrimination (AUC/C)")
        values.append(cmp["local_discrimination"])
        cis.append(cmp["local_discrimination_ci"])
        refs.append(cmp["published_discrimination"])
        bands.append([(cmp["published_discrimination"] - high, cmp["published_discrimination"] + high, 0.14),
                      (cmp["published_discrimination"] - low, cmp["published_discrimination"] + low, 0.30)])
    labels.append("Calibration slope")
    values.append(cmp["slope"])
    cis.append(cmp["slope_ci"])
    refs.append(1.0)
    bands.append([(sLow, sHigh, 0.30)])
    for y, (value, ci, ref, rowBands) in enumerate(zip(values, cis, refs, bands)):
        for start, end, alpha in rowBands:
            ax.fill_betweenx([y - 0.3, y + 0.3], start, end, color=c["series"], alpha=alpha, lw=0,
                             label="Acceptable range" if y == 0 and alpha == 0.30 else None)
        ax.plot([ref, ref], [y - 0.35, y + 0.35], color=c["text"], lw=2,
                label="Published / ideal" if y == 0 else None)
        if ci and None not in ci:
            ax.errorbar(value, y, xerr=[[value - ci[0]], [ci[1] - value]], fmt="none",
                        ecolor=c["contrast"], elinewidth=2, capsize=5, capthick=2)
        ax.plot(value, y, "o", color=c["contrast"], ms=10, mec=c["surface"], mew=1.5,
                label="Local estimate (95% CI)" if y == 0 else None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, color=c["text"])
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)
    note = "" if cmp["published_discrimination"] is not None else " (no published discrimination)"
    ax.set_title(f"Comparison with published{note}")
    ax.set_xlabel(f"Acceptable: AUC/C within ±{low} (darker) or ±{high}; slope {sLow}–{sHigh}")
    _legend(ax, c, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
