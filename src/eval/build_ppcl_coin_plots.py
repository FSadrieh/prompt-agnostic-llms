"""
Per-model diagnostic figures for the prompt-robustness paper.

Reads model names, methods, and settings from cfgs/experiments.yaml and pulls the
cross-template quantities straight out of each run's summary (the same machinery
build_paper_plot.py / compare_runs.py use), so the numbers always match the tables.

Two figures, each a 1xN small-multiple (one panel per model):

  Figure 1  JS divergence       contrast = validation (in-distribution) vs test (held-out)
                                 -> PPCL's reduction is in-distribution and does not transfer
  Figure 2  hidden-state margin  contrast = gen vs teacher-forced (lm)
                                 -> CoIN's alignment lives in the lm view, not at generation

Convention shared by both figures:
  filled marker  = deployment-relevant condition  (test  / gen)
  hollow marker  = training-adjacent condition     (val   / lm)
  connecting line joins the two for the same method.

single_0/1/2, ties, and dare_ties are each shown as their own row (no merging into a
pseudo "single" method), matching build_margin_accuracy_plot.py's per-method handling.
A gold ★ marks the statistically-best group for EACH marker independently -- both conditions in
every figure (JS: val + test; margin: lm + gen) -- computed with the same paired bootstrap the
tables use (see SIG_SPEC). Set calculate_ci=false to skip it, or overwrite_significance=true to
ignore the cached bootstrap groups.

Cross-template metrics (JS divergence, hidden-state similarity margin) are only computed for
template_mode=majority runs, so this script always loads majority-mode results.

Usage:
    python src/eval/build_ppcl_coin_plots.py --config cfgs/experiments.yaml [key=value ...]
"""

from __future__ import annotations

import sys
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from omegaconf import DictConfig
from torchtune import config

from src.eval.compare_runs import get_bootstrap_results, load_runs, resolve_plot_path

# ----------------------------------------------------------------------
# Style. Mirrors build_paper_plot.py: serif Times, gold star glyph, thin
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

# The ★ glyph is missing from Times, so draw it with a font that has it (as build_paper_plot does).
STAR_FONT = FontProperties(family="DejaVu Sans")
STAR_COLOR = "#c8960c"

GREY = "#7a7a76"  # ordinary methods
HL_PPCL = "#d85a30"  # coral  -> highlighted in the JS figure
HL_COIN = "#1d9e75"  # teal   -> highlighted in the margin figure
HL_PPCL_T = "#993c1d"
HL_COIN_T = "#0f6e56"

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
LABELS = {
    "all_shuffled": "all-shuffled",
    "all_in_one_batch": "all-in-one-batch",
    "one_at_a_time": "one-at-a-time",
    "ties": "TIES",
    "dare_ties": "DARE-TIES",
    "ppcl": "PPCL",
    "coin": "CoIN",
    "single_0": "single (T0, baseline)",
    "single_1": "single (T1)",
    "single_2": "single (T2)",
}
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
# Significance.  A gold ★ is drawn next to EACH marker (filled and hollow) for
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
    runs: dict, model_name: str, split: str, cross_metric: str, higher_is_better: bool, overwrite_significance: bool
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
                                runs, model_name, sig_split, cross_metric, higher_is_better, overwrite_significance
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


def _draw_marker(ax, x, y, color, filled):
    if filled:
        ax.plot(x, y, "o", color=color, ms=MS, zorder=3)
    else:
        ax.plot(x, y, "o", mfc="white", mec=color, mew=1.3, ms=MS, zorder=3)


def _star(ax, x, y, ha="center", y_off=0.28):
    ax.text(x, y + y_off, "★", color=STAR_COLOR, fontsize=12, ha=ha, va="bottom", zorder=6, fontproperties=STAR_FONT)


def _panel(ax, model, field_filled, field_hollow, highlight, sig_filled, sig_hollow, hl_color, hl_text, clip=None):
    """One model panel: a dumbbell per method between the hollow and filled
    conditions.  `clip` (or None) caps the x-axis; values beyond it are drawn
    at the edge with an arrow and the true number."""
    rows = list(enumerate(DISPLAY_ORDER))
    n = len(rows)

    # decide x-limit
    in_scale = []
    for _, method in rows:
        in_scale.append(field_filled(model, method))
        hv = field_hollow(model, method)
        if clip is None or hv <= clip:
            in_scale.append(hv)
    xmax = clip if clip is not None else max(in_scale) * 1.18
    xmax = max(xmax, max(in_scale) * 1.10)
    ax.set_xlim(0, xmax)

    for idx, method in rows:
        y = n - 1 - idx
        is_hl = method == highlight
        color = hl_color if is_hl else GREY
        zb = 4 if is_hl else 2

        xf = field_filled(model, method)
        xh = field_hollow(model, method)
        clipped = xh > xmax

        x_h_draw = min(xh, xmax)
        ax.plot(
            [xh if not clipped else xmax, xf],
            [y, y],
            color=color,
            lw=LW_LINE if is_hl else 1.0,
            alpha=0.9 if is_hl else 0.6,
            zorder=zb,
            solid_capstyle="round",
        )
        _draw_marker(ax, xf, y, color, filled=True)
        if clipped:
            ax.annotate(
                "", xy=(xmax, y), xytext=(xmax - xmax * 0.06, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3)
            )
            ax.text(xmax, y + 0.28, f"{xh:.2f}", color=hl_text, fontsize=7.5, ha="right", va="bottom")
        else:
            _draw_marker(ax, x_h_draw, y, color, filled=False)

        # Star each marker that is in its own condition's statistically-best group.
        if method in sig_filled:
            _star(ax, xf, y)
        if method in sig_hollow:
            if clipped:
                # hollow marker is off-scale (drawn as an arrow + value text at the edge);
                # stack the star above that value text so they don't collide.
                _star(ax, xmax, y, ha="right", y_off=0.52)
            else:
                _star(ax, x_h_draw, y)

    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels([LABELS[m] for m in reversed(DISPLAY_ORDER)])
    ax.set_title(model, fontweight="normal")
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

        highlight, hlc, hlt = "ppcl", HL_PPCL, HL_PPCL_T
        xlabel = f"JS divergence ({view})"
        leg_hollow, leg_filled = "validation (in-dist.)", "test (held-out)"
        models = _drawable_models(data, models, ["test", "val"], [f"js_{view}"])
    elif kind == "margin":
        split = "test"

        def filled(m, me):
            return data[split][m][me]["m_gen"]  # gen

        def hollow(m, me):
            return data[split][m][me]["m_lm"]  # teacher-forced

        highlight, hlc, hlt = "coin", HL_COIN, HL_COIN_T
        xlabel = "hidden-state margin (test)"  # per-panel autoscale; CoIN's lm is clipped + annotated
        models = _drawable_models(data, models, ["test"], ["m_gen", "m_lm"])
    else:
        raise ValueError(kind)

    if not models:
        warnings.warn(f"No models with complete data for '{kind}' figure; skipping {outfile}.")
        return

    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 2.9 * len(DISPLAY_ORDER) / 6), squeeze=False)
    axes = axes[0]
    for ax, model in zip(axes, models):
        # for margin, clip each panel just above its in-range values so the
        # huge CoIN lm value does not flatten everything else
        panel_clip = None
        if kind == "margin":
            vals = [filled(model, me) for me in DISPLAY_ORDER]
            vals += [hollow(model, me) for me in DISPLAY_ORDER if me != highlight]  # exclude CoIN's outlier lm
            panel_clip = max(vals) * 1.18
        _panel(
            ax,
            model,
            filled,
            hollow,
            highlight,
            sig["filled"].get(model, set()),
            sig["hollow"].get(model, set()),
            hlc,
            hlt,
            clip=panel_clip,
        )
        ax.set_xlabel(xlabel)

    for ax in axes[1:]:
        ax.set_yticklabels([])

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=GREY,
            lw=0,
            mfc="white",
            mec=GREY,
            mew=1.3,
            ms=MS,
            label=leg_hollow if kind == "js" else "teacher-forced (lm)",
        ),
        Line2D([0], [0], marker="o", color=GREY, lw=0, ms=MS, label=leg_filled if kind == "js" else "gen"),
        Line2D([0], [0], marker="*", color=STAR_COLOR, lw=0, ms=10, label="stat. best in metric"),
    ]
    fig.legend(handles=handles, ncol=3, loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(outfile, bbox_inches="tight", dpi=300)
    fig.savefig(outfile.replace(".png", ".pdf"), bbox_inches="tight", dpi=300)
    print("wrote", outfile)
    plt.close(fig)


@config.parse
def main(cfg: DictConfig) -> None:
    model_names: list[str] = list(cfg.model_names)
    methods: list[str] = list(cfg.methods)
    overwrite: bool = cfg.get("overwrite", False)
    calculate_ci: bool = cfg.get("calculate_ci", True)
    overwrite_significance: bool = cfg.get("overwrite_significance", False)

    # Cross-template metrics only exist for majority-mode runs.
    # The JS figure needs both splits; the margin figure only needs test.
    data, sig = load_data(model_names, methods, ["test", "val"], "majority", overwrite, calculate_ci, overwrite_significance)

    make_figure("js", resolve_plot_path(None, "js_divergence_per_model.png"), data, model_names, sig["js"])
    make_figure("margin", resolve_plot_path(None, "hidden_margin_per_model.png"), data, model_names, sig["margin"])


if __name__ == "__main__":
    sys.exit(main())
