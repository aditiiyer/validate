"""Write a run's result plots (evaluation.plots) to image files."""

import os

import matplotlib
from matplotlib.figure import Figure

from validate.evaluation.plots import COLORS, PLOTS, draw

EXPORT_COLORS = {**COLORS, "surface": "#ffffff"}

# label -> (file extension, dpi; None for vector formats)
EXPORT_FORMATS = {"png (300 dpi)": ("png", 300), "tiff (300 dpi)": ("tiff", 300),
                  "pdf (vector)": ("pdf", None), "svg (vector)": ("svg", None)}
EXPORT_SIZE_INCHES = (7.0, 4.5)
EXPORT_FONT_SIZE = 9
EXPORT_SUBFOLDER = "plots"

def exportPlan(log, outDir, formatLabel):
    """[(plot, horizon, path)] that exportPlots writes: one file per plot; for Cox models, one
    discrimination plot per supported horizon and a calibration plot where it can be drawn.
    Names end with the sub-population, if one is selected.

    Args:
        log (dict): the run log (see export_results).
        outDir (str): folder plots/ is in.
        formatLabel (str): a key of EXPORT_FORMATS.

    Returns:
        list of (str, int or None, str): the plot's name (see evaluation.plots.PLOTS), its horizon in months
        (None if it has none) and its file path.
    """
    extension, _ = EXPORT_FORMATS[formatLabel]
    folder = os.path.join(outDir, EXPORT_SUBFOLDER)
    if log["tool"]["model_kind"] == "cox":
        horizons = [h for h, entry in log["metrics"]["horizons_months"].items() if entry["supported"]]
        items = ([(PLOTS[0], h) for h in horizons if h in log["_plot"]["bins"]]
                 + [(PLOTS[1], h) for h in horizons] + [(PLOTS[2], None)])
    else:
        items = [(plot, None) for plot in PLOTS]
    tag = log["subpopulation"].get("tag")
    return [(plot, h, os.path.join(folder, f"{plot}{'' if h is None else f' {h} months'}{f'_{tag}' if tag else ''}"
                                           f".{extension}"))
            for plot, h in items]


def exportPlots(log, outDir, formatLabel, progress=None):
    """Write the plots to <outDir>/plots, on white, at EXPORT_SIZE_INCHES and EXPORT_FONT_SIZE;
    text stays editable in PDF and SVG. progress(done, total) is called after each file.
    Returns the paths written.

    Args:
        log (dict): the run log (see export_results).
        outDir (str): folder to write plots/ in; created if needed.
        formatLabel (str): a key of EXPORT_FORMATS.
        progress (callable): optional f(done, total) hook.

    Returns:
        list[str]: the paths written.
    """
    _, dpi = EXPORT_FORMATS[formatLabel]
    plan = exportPlan(log, outDir, formatLabel)
    os.makedirs(os.path.join(outDir, EXPORT_SUBFOLDER), exist_ok=True)
    rc = {"font.size": EXPORT_FONT_SIZE, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
    with matplotlib.rc_context(rc):
        for i, (plot, horizon, path) in enumerate(plan, 1):
            figure = Figure(figsize=EXPORT_SIZE_INCHES)
            draw(figure, log, plot, horizon, EXPORT_COLORS)
            kwargs = {"pil_kwargs": {"compression": "tiff_lzw"}} if path.endswith(".tiff") else {}
            figure.savefig(path, dpi=dpi or "figure", facecolor=EXPORT_COLORS["surface"],
                           bbox_inches="tight", pad_inches=0.05, **kwargs)
            if progress:
                progress(i, len(plan))
    return [path for _, _, path in plan]
