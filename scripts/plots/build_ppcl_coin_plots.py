"""
Per-model diagnostic figures for the prompt-robustness paper.

Reads model names, methods, and settings from cfgs/main_experiments.yaml and pulls the
cross-template quantities straight out of each run's summary (the same machinery
build_robustness_grid_plot.py / compare_runs.py use), so the numbers always match the tables.

Two figures, each a small-multiple grid (one panel per model):

  Figure 1  JS divergence       contrast = validation (in-distribution) vs test (held-out)
                                 -> PPCL's reduction is in-distribution and does not transfer
  Figure 2  hidden-state margin  contrast = gen vs teacher-forced (lm)
                                 -> CoIN's alignment lives in the lm view, not at generation

Convention shared by both figures:
  circle marker  = deployment-relevant condition  (test  / gen)
  square marker  = training-adjacent condition     (val   / lm)
  connecting line joins the two for the same method.

The highlighted method (PPCL in the JS figure, CoIN in the margin figure) leads each
panel's row order; single_0/1/2, ties, and dare_ties are each shown as their own row
(no merging into a pseudo "single" method), matching build_margin_accuracy_plot.py's
per-method handling.
A significance star marks the statistically-best group for EACH marker independently --
gold for the circle (deployment) condition, blue for the square (training-adjacent)
condition -- both conditions in every figure (JS: val + test; margin: lm + gen),
computed with the same paired bootstrap the tables use (see SIG_SPEC). Set
calculate_ci=false to skip it, or overwrite_significance=true to ignore the cached
bootstrap groups.

Cross-template metrics (JS divergence, hidden-state similarity margin) are only computed for
template_mode=majority runs, so this script always loads majority-mode results.

Usage:
    python scripts/plots/build_ppcl_coin_plots.py --config cfgs/main_experiments.yaml [key=value ...]
"""

from __future__ import annotations

import math
import sys
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

from scripts.plots.labels import DIFF_LABEL, DIFF_PROMPT, JS_PROMPT, METHOD_LABELS, MODEL_LABELS
from src.eval.compare_runs import get_bootstrap_results, load_runs, resolve_plot_path

# ----------------------------------------------------------------------
# Style. Mirrors build_robustness_grid_plot.py: serif Times, gold star glyph, thin
# spines, embeddable (Type-42) fonts.
# ----------------------------------------------------------------------
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
        "figure.dpi": 150,
    }
)

# The ★ glyph is missing from Times, so draw it with a font that has it (as build_robustness_grid_plot does).
STAR_FONT = FontProperties(family="DejaVu Sans")
STAR_COLOR_FILLED = "#c8960c"  # gold  -> significance of the circle (deployment) condition
STAR_COLOR_HOLLOW = "#3b6fa5"  # blue  -> significance of the square (training-adjacent) condition

GREY = "#7a7a76"  # ordinary methods
HL_PPCL = "#d85a30"  # coral  -> highlighted in the JS figure
HL_COIN = "#1d9e75"  # teal   -> highlighted in the margin figure

# Top-to-bottom order of methods in each panel, with display labels.
DISPLAY_ORDER = [
    "all_shuffled",
    "all_in_one_batch",
    "one_at_a_time",
    "ties",
    "dare_ties",
    "ppcl",
    "coin",
    "single_0",
    "single_1",
    "single_2",
]
# Row labels come from the canonical METHOD_LABELS (scripts/plots/labels.py).
# ----------------------------------------------------------------------
# DATA loading.  DATA[split][model][method] = {js_gen, js_lm, m_gen, m_lm},
# pulled from each run's summary["overall"] cross-template metrics.
# ----------------------------------------------------------------------
# plot field -> cross-template metric key in summary["overall"]
CROSS_FIELDS: dict[str, str] = {
    "js_gen": "js_div_gen",
    "js_lm": "js_div_lm",
    "m_gen": "hidden_sim_margin_gen",
    "m_lm": "hidden_sim_margin_lm",
}

# ----------------------------------------------------------------------
# Significance.  A star is drawn next to EACH marker (circle and square) for
# every method in that condition's statistically-best group, computed with the
# same paired bootstrap (get_bootstrap_results) the tables use -- over the
# *displayed* methods (DISPLAY_ORDER), so the best group can differ from the
# raw table.  Each marker is bootstrapped on its own condition:
#   kind -> position -> (split, cross-template metric, higher_is_better)
# JS:     filled = test / hollow = val (both js_div_gen, lower is better)
# margin: filled = gen / hollow = lm  (both test split, higher is better)
# ----------------------------------------------------------------------
SIG_SPEC: dict[str, dict[str, tuple[str, str, bool]]] = {
    "js": {
        "filled": ("test", "js_div_gen", False),  # test (held-out)
        "hollow": ("val", "js_div_gen", False),  # validation (in-dist.)
    },
    "margin": {
        "filled": ("test", "hidden_sim_margin_gen", True),  # gen
        "hollow": ("test", "hidden_sim_margin_lm", True),  # teacher-forced (lm)
    },
}


def _significance_for_model(
    runs: dict,
    model_name: str,
    experiment_name: str,
    split: str,
    cross_metric: str,
    higher_is_better: bool,
    overwrite_significance: bool,
) -> set[str]:
    """Bootstrap the statistically-best group over the displayed methods for one model and split.

    `runs` must be the runs loaded for `split` (its per-example `cross_metric` is what gets resampled)."""
    rows: list[dict] = []
    frames: list[pd.DataFrame] = []

    def _scores(df: pd.DataFrame, label: str) -> pd.DataFrame:
        sub = df.loc[df[cross_metric].notna(), ["dataset", "template", "example_id", cross_metric]].copy()
        sub["run"] = label
        return sub

    for method in DISPLAY_ORDER:
        run_name = f"{model_name}_{method}"
        if run_name not in runs:
            continue
        df, summary = runs[run_name]
        val = summary["overall"].get(cross_metric, {}).get("avg")
        if val is None:
            continue
        rows.append({"run": method, f"{cross_metric}_avg": val})
        frames.append(_scores(df, method))

    if len(rows) < 2:
        return set()
    summary_df = pd.DataFrame(rows).set_index("run")
    merged_scores = pd.concat(frames, ignore_index=True)
    return get_bootstrap_results(
        experiment_name,
        split,
        "majority",
        "avg",
        cross_metric,
        summary_df,
        merged_scores,
        higher_is_better=higher_is_better,
        overwrite_significance=overwrite_significance,
    )


def _extract_fields(summary: dict) -> dict:
    """Pull the four cross-template plot fields out of a run summary."""
    overall = summary.get("overall", {})
    out = {}
    for field, cross_metric in CROSS_FIELDS.items():
        entry = overall.get(cross_metric)
        out[field] = entry.get("avg") if entry else None
    return out


def load_data(
    model_names: list[str],
    methods: list[str],
    splits: list[str],
    template_mode: str,
    overwrite: bool,
    experiment_name: str = "ppcl_coin",
    calculate_ci: bool = True,
    overwrite_significance: bool = False,
) -> tuple[dict, dict]:
    """Build DATA[split][model][method] = {js_gen, js_lm, m_gen, m_lm} from run summaries,
    plus SIG[kind][model] = {statistically-best methods} bootstrapped on the test (deployment) split."""
    data: dict = {split: {} for split in splits}
    sig: dict = {kind: {pos: {} for pos in positions} for kind, positions in SIG_SPEC.items()}
    for split in splits:
        for model_name in model_names:
            run_specs = [f"{model_name}_{m}" for m in methods]
            runs = load_runs(
                run_specs,
                {"model_name": model_name, "split": split, "overwrite": overwrite, "template_mode": template_mode},
            )
            entry: dict = {}
            for method in methods:
                run_name = f"{model_name}_{method}"
                if run_name in runs:
                    entry[method] = _extract_fields(runs[run_name][1])
            # keep only the methods the figures actually draw, in display order
            data[split][model_name] = {m: entry[m] for m in DISPLAY_ORDER if m in entry}

            # Bootstrap the best group for every marker whose condition lives on this split.
            if calculate_ci:
                for kind, positions in SIG_SPEC.items():
                    for pos, (sig_split, cross_metric, higher_is_better) in positions.items():
                        if sig_split == split:
                            sig[kind][pos][model_name] = _significance_for_model(
                                runs,
                                model_name,
                                experiment_name,
                                sig_split,
                                cross_metric,
                                higher_is_better,
                                overwrite_significance,
                            )
    return data, sig


def _drawable_models(data: dict, models: list[str], splits: list[str], fields: list[str]) -> list[str]:
    """Models that have every DISPLAY_ORDER method with non-None `fields` in all `splits`."""
    ok = []
    for model in models:
        complete = all(
            method in data.get(split, {}).get(model, {}) and all(data[split][model][method].get(f) is not None for f in fields)
            for split in splits
            for method in DISPLAY_ORDER
        )
        if complete:
            ok.append(model)
        else:
            warnings.warn(f"Skipping model '{model}': missing cross-template data for {fields} in {splits}.")
    return ok


MS = 5.0  # marker size
LW_LINE = 1.3  # connector width


def _draw_marker(ax, x, y, color, shape):
    """`shape` is 'circle' (deployment-relevant condition) or 'square' (training-adjacent)."""
    marker = "o" if shape == "circle" else "s"
    ms = MS if shape == "circle" else MS * 0.85
    ax.plot(x, y, marker=marker, color=color, mec=color, mfc=color, ms=ms, zorder=3)


def _star(ax, x, y, color, side="right"):
    """Significance star placed beside its marker (not on top of it)."""
    xlim = ax.get_xlim()
    off = 0.035 * (xlim[1] - xlim[0])
    if side == "right":
        ax.text(x + off, y, "★", color=color, fontsize=11, ha="left", va="center", zorder=6, fontproperties=STAR_FONT)
    else:
        ax.text(x - off, y, "★", color=color, fontsize=11, ha="right", va="center", zorder=6, fontproperties=STAR_FONT)


def _outside_side(x_self, x_other):
    """Which side of `x_self` is away from `x_other` -- i.e. the side a marker's own
    significance star should sit on so it never lands on the connecting line."""
    return "left" if x_self <= x_other else "right"


def _panel(ax, model, field_filled, field_hollow, display_order, highlight, sig_filled, sig_hollow, hl_color):
    """One model panel: a dumbbell per method between the square (training-adjacent) and
    circle (deployment-relevant) conditions, drawn to scale (no clipping)."""
    rows = list(enumerate(display_order))
    n = len(rows)

    xmax = max(max(field_filled(model, m), field_hollow(model, m)) for m in display_order) * 1.18
    ax.set_xlim(0, xmax)

    for idx, method in rows:
        y = n - 1 - idx
        is_hl = method == highlight
        color = hl_color if is_hl else GREY
        zb = 4 if is_hl else 2

        xf = field_filled(model, method)
        xh = field_hollow(model, method)

        ax.plot(
            [xh, xf],
            [y, y],
            color=color,
            lw=LW_LINE if is_hl else 1.0,
            alpha=0.9 if is_hl else 0.6,
            zorder=zb,
            solid_capstyle="round",
        )
        _draw_marker(ax, xf, y, color, shape="circle")
        _draw_marker(ax, xh, y, color, shape="square")

        # Significance stars sit on the outside of their own marker -- i.e. away from the
        # *other* marker on the same dumbbell, whichever side that happens to be -- so they
        # never land on the connecting line. Gold = circle (filled) condition, blue = square
        # (hollow) condition, keeping the two conditions' best-groups visually distinct.
        if method in sig_filled:
            _star(ax, xf, y, STAR_COLOR_FILLED, side=_outside_side(xf, xh))
        if method in sig_hollow:
            _star(ax, xh, y, STAR_COLOR_HOLLOW, side=_outside_side(xh, xf))

    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([METHOD_LABELS[m] for m in reversed(display_order)])
    ax.set_title(MODEL_LABELS.get(model, model), fontweight="normal")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_tick_params(length=3)
    ax.grid(axis="x", color="black", alpha=0.06, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def make_figure(kind, outfile, data, models, sig):
    """kind = 'js'  -> validation vs test, gen view, PPCL highlighted
    kind = 'margin' -> gen vs lm, test split, CoIN highlighted
    sig  -> {"filled": {model: {best methods}}, "hollow": {model: {best methods}}}"""
    if kind == "js":
        view = "gen"

        def filled(m, me):
            return data["test"][m][me][f"js_{view}"]  # test

        def hollow(m, me):
            return data["val"][m][me][f"js_{view}"]  # validation

        highlight, hlc = "ppcl", HL_PPCL
        xlabel = JS_PROMPT  # gen view = prompt read-out
        leg_hollow, leg_filled = "validation (in-dist.)", "test (held-out)"
        cond_filled, cond_hollow = "test", "validation"
        models = _drawable_models(data, models, ["test", "val"], [f"js_{view}"])
    elif kind == "margin":
        split = "test"

        def filled(m, me):
            return data[split][m][me]["m_gen"]  # gen

        def hollow(m, me):
            return data[split][m][me]["m_lm"]  # teacher-forced

        highlight, hlc = "coin", HL_COIN
        xlabel = r"$\mathrm{Diff}^{\bullet}$"  # per-panel autoscale; CoIN's huge lm value is drawn to scale
        leg_hollow, leg_filled = DIFF_LABEL, DIFF_PROMPT
        cond_filled, cond_hollow = "prompt", "label"
        models = _drawable_models(data, models, ["test"], ["m_gen", "m_lm"])
    else:
        raise ValueError(kind)

    if not models:
        warnings.warn(f"No models with complete data for '{kind}' figure; skipping {outfile}.")
        return

    # The highlighted method (PPCL / CoIN) leads each panel instead of getting a separate title.
    display_order = [highlight] + [m for m in DISPLAY_ORDER if m != highlight]

    n_models = len(models)
    ncols = math.ceil(math.sqrt(n_models))
    nrows = math.ceil(n_models / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 2.55 * len(DISPLAY_ORDER) / 6 * nrows), squeeze=False)
    flat_axes = axes.flatten()
    for i, (ax, model) in enumerate(zip(flat_axes, models)):
        _panel(
            ax,
            model,
            filled,
            hollow,
            display_order,
            highlight,
            sig["filled"].get(model, set()),
            sig["hollow"].get(model, set()),
            hlc,
        )
        ax.set_xlabel(xlabel)
        if i % ncols != 0:
            ax.set_yticklabels([])

    for ax in flat_axes[n_models:]:
        ax.axis("off")

    handles = [
        Line2D([0], [0], marker="s", color=GREY, lw=0, ms=MS * 0.85, label=leg_hollow),
        Line2D([0], [0], marker="o", color=GREY, lw=0, ms=MS, label=leg_filled),
        Line2D([0], [0], marker="*", color=STAR_COLOR_FILLED, lw=0, ms=10, label=f"stat. best ({cond_filled})"),
        Line2D([0], [0], marker="*", color=STAR_COLOR_HOLLOW, lw=0, ms=10, label=f"stat. best ({cond_hollow})"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(outfile, bbox_inches="tight", dpi=300)
    fig.savefig(outfile.replace(".png", ".pdf"), bbox_inches="tight", dpi=300)
    print("wrote", outfile)
    plt.close(fig)


@config.parse
def main(cfg: DictConfig) -> None:
    experiment_name: str = cfg.get("experiment_name", "ppcl_coin")
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)

    # Cross-template metrics only exist for majority-mode runs.
    # The JS figure needs both splits; the margin figure only needs test.
    data, sig = load_data(
        model_names, methods, ["test", "val"], "majority", overwrite, experiment_name, calculate_ci, overwrite_significance
    )

    make_figure("js", resolve_plot_path(None, "js_divergence_per_model.png"), data, model_names, sig["js"])
    make_figure("margin", resolve_plot_path(None, "hidden_margin_per_model.png"), data, model_names, sig["margin"])


if __name__ == "__main__":
    sys.exit(main())
