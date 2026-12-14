"""Render the README / docs figures from the metrics files in docs/ (light + dark PNGs).

Run from backend/ (its venv has matplotlib via the [dev] extra):
    .venv\\Scripts\\python ..\\scripts\\make_figures.py
Inputs: docs/results/metrics_phase1_run2_15cat.json (notebook, GPU), docs/results/metrics_phase1_run5_backend.json
(backend, CPU), docs/results/metrics_phase1_run4_tradeoffs.json, docs/results/scores_bottle.json
(`eval_mvtec.py --scores-out`). Output: docs/figures/<name>-{light,dark}.png

Palette: brand-adjacent blue / terracotta / teal, checked with the dataviz validator
(CVD + contrast) for both surfaces. PatchCore has no training loss (no gradient training),
so the figures show what it does have: AUROC, latency, false alarms and score separation.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "figures"

THEMES = {
    "light": {
        "surface": "#FCFCFB",
        "text": "#0B0B0B",
        "muted": "#52514E",
        "grid": "#E6E4DF",
        "series": ["#1F6FB0", "#D0623A", "#1A9E78"],
    },
    "dark": {
        "surface": "#1A1A19",
        "text": "#F0EFEC",
        "muted": "#C3C2B7",
        "grid": "#3A3936",
        "series": ["#3C88CC", "#DD7049", "#1E9E7A"],
    },
}
PCT = FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v - round(v, 2)) < 1e-9 else f"{v:.1%}")


def load(name: str) -> dict:
    return json.loads((DOCS / "results" / name).read_text(encoding="utf-8"))


def style(ax, t, grid_axis="x"):
    ax.set_facecolor(t["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9, length=0)
    ax.grid(axis=grid_axis, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def figure(t, w, h, ncols=1):
    fig, axes = plt.subplots(1, ncols, figsize=(w, h), facecolor=t["surface"])
    return fig, np.atleast_1d(axes)


def title(fig, t, text, sub):
    fig.text(0.02, 0.97, text, color=t["text"], fontsize=13, weight="bold", va="top")
    fig.text(0.02, 0.905, sub, color=t["muted"], fontsize=9.5, va="top")


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{theme}.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def auroc_by_category(t, theme):
    cpu, gpu = load("metrics_phase1_run5_backend.json"), load("metrics_phase1_run2_15cat.json")
    cats = sorted(cpu, key=lambda c: (cpu[c]["image_auroc"], cpu[c]["pixel_auroc"]))
    fig, axes = figure(t, 11, 6.4, 2)
    y = np.arange(len(cats))
    for ax, key, label in zip(
        axes, ("image_auroc", "pixel_auroc"), ("Image AUROC", "Pixel AUROC"), strict=True
    ):
        style(ax, t)
        a = np.array([cpu[c][key] for c in cats])
        b = np.array([gpu[c][key] for c in cats])
        ax.hlines(y, np.minimum(a, b), np.maximum(a, b), color=t["grid"], linewidth=2)
        ax.scatter(
            b,
            y,
            s=46,
            color=t["series"][1],
            edgecolor=t["surface"],
            linewidth=1.5,
            label="Notebook · PyTorch GPU (bank 10%)",
            zorder=3,
        )
        ax.scatter(
            a,
            y,
            s=46,
            color=t["series"][0],
            edgecolor=t["surface"],
            linewidth=1.5,
            label="Backend · ONNX on CPU (bank ≤ 5k)",
            zorder=4,
        )
        ax.set_yticks(y, cats, color=t["text"], fontsize=9.5)
        ax.set_xlim(0.92, 1.003)
        ax.xaxis.set_major_formatter(PCT)
        ax.axvline(0.95, color=t["muted"], linewidth=1, linestyle=(0, (4, 4)))
        ax.text(0.951, len(cats) - 0.4, "95% target", color=t["muted"], fontsize=8.5)
        ax.set_title(
            f"{label} · mean {a.mean():.1%} (CPU) vs {b.mean():.1%} (GPU)",
            color=t["text"],
            fontsize=10.5,
            loc="left",
            pad=10,
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::-1],
        labels[::-1],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.985),
        ncol=2,
        frameon=False,
        fontsize=9,
        labelcolor=t["text"],
    )
    title(
        fig,
        t,
        "PatchCore on MVTec AD: 15 categories",
        "The CPU backend matches the GPU notebook: −0.14 pt image AUROC on average.",
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.8, bottom=0.07, wspace=0.32)
    save(fig, "auroc_by_category", theme)


def bank_tradeoff(t, theme):
    r4 = load("metrics_phase1_run4_tradeoffs.json")["bank_size"]
    cpu, gpu = load("metrics_phase1_run5_backend.json"), load("metrics_phase1_run2_15cat.json")
    fig, axes = figure(t, 11, 4.6, 2)

    ax = axes[0]
    style(ax, t, "y")
    order = np.argsort(r4["bank"])
    banks = [r4["bank"][i] for i in order]
    ms = [r4["single_image_ms"][i] for i in order]
    x = np.arange(len(banks))
    bars = ax.bar(x, ms, width=0.55, color=t["series"][0], edgecolor=t["surface"], linewidth=2)
    ax.bar_label(bars, [f"{m} ms" for m in ms], padding=3, color=t["text"], fontsize=9)
    ax.set_xticks(x, [f"{b:,}" for b in banks], color=t["text"])
    ax.set_xlabel("memory bank size (patches)", color=t["muted"], fontsize=9)
    ax.text(
        0,
        -0.2,
        "Single run; feature extraction varies ±0.15 s, so 2,140 vs 4,280 is noise.",
        transform=ax.transAxes,
        color=t["muted"],
        fontsize=8.5,
    )
    ax.set_ylim(0, max(ms) * 1.18)
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(True)
    ax.set_title(
        "Bottle: one-image latency on CPU (image AUROC 100% at every size)",
        color=t["text"],
        fontsize=10.5,
        loc="left",
        pad=10,
    )

    ax = axes[1]
    style(ax, t)
    d = {c: (cpu[c]["image_auroc"] - gpu[c]["image_auroc"]) * 100 for c in cpu}
    cats = sorted(d, key=d.get)
    vals = np.array([d[c] for c in cats])
    colors = [
        t["series"][1] if v < -0.05 else t["series"][0] if v > 0.05 else t["grid"] for v in vals
    ]
    y = np.arange(len(cats))
    ax.barh(y, vals, height=0.62, color=colors, edgecolor=t["surface"], linewidth=1.5)
    ax.axvline(0, color=t["muted"], linewidth=1)
    for yi, v in zip(y, vals, strict=True):
        if abs(v) >= 0.05:
            ax.text(
                v + (0.06 if v > 0 else -0.06),
                yi,
                f"{v:+.1f}",
                va="center",
                ha="left" if v > 0 else "right",
                color=t["text"],
                fontsize=8.5,
            )
    ax.set_yticks(y, cats, color=t["text"], fontsize=9)
    ax.set_xlim(-1.9, 0.9)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f} pt" if v else "0"))
    ax.set_title(
        "Image AUROC change from capping the bank at 5,000",
        color=t["text"],
        fontsize=10.5,
        loc="left",
        pad=10,
    )

    title(
        fig,
        t,
        "Memory bank size: speed vs accuracy",
        "A 5,000-patch cap makes CPU inspection 2–3× faster; small-detail categories lose ~1 pt.",
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.18, wspace=0.28)
    save(fig, "bank_tradeoff", theme)


def threshold_rules(t, theme):
    r = load("metrics_phase1_run4_tradeoffs.json")["threshold_rules"]
    rules = list(r["worst_false_alarm_rate"])
    fig, axes = figure(t, 8, 4.6)
    ax = axes[0]
    style(ax, t, "y")
    x = np.arange(len(r["n_good"]))
    w = 0.24
    for i, rule in enumerate(rules):
        vals = r["worst_false_alarm_rate"][rule]
        bars = ax.bar(
            x + (i - 1) * w,
            vals,
            width=w,
            color=t["series"][i],
            edgecolor=t["surface"],
            linewidth=2,
            label=rule,
        )
        ax.bar_label(bars, [f"{v:.0%}" for v in vals], padding=3, color=t["text"], fontsize=8.5)
    ax.set_xticks(x, [f"{n} good photos" for n in r["n_good"]], color=t["text"])
    ax.set_ylim(0, 0.68)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylabel("worst-case false alarms on good photos", color=t["muted"], fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=t["text"], loc="upper right")
    title(
        fig,
        t,
        "Automatic threshold: false alarms by rule",
        "Bottle, 20% hold-out, worst of 3 random splits. mean + 3σ keeps 100% recall;\n"
        "max × 1.2 drops recall to 97% with 20 photos.",
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.8, bottom=0.1)
    save(fig, "threshold_rules", theme)


def bottle_scores(t, theme):
    d = load("scores_bottle.json")["bottle"]
    labels, scores = np.array(d["labels"], bool), np.array(d["scores"])
    fig, axes = figure(t, 11, 4.4, 2)

    ax = axes[0]
    style(ax, t, "both")
    thr = np.r_[np.inf, np.sort(scores)[::-1]]
    tpr = [(scores[labels] >= s).mean() for s in thr]
    fpr = [(scores[~labels] >= s).mean() for s in thr]
    ax.plot([0, 1], [0, 1], color=t["muted"], linewidth=1, linestyle=(0, (4, 4)))
    ax.plot(fpr, tpr, color=t["series"][0], linewidth=2, drawstyle="steps-post")
    auc = float(np.trapezoid(tpr, fpr))
    ax.text(0.55, 0.12, f"AUROC {auc:.1%}", color=t["text"], fontsize=11, weight="bold")
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("false positive rate", color=t["muted"], fontsize=9)
    ax.set_ylabel("true positive rate", color=t["muted"], fontsize=9)
    ax.set_title("ROC curve", color=t["text"], fontsize=10.5, loc="left", pad=10)

    ax = axes[1]
    style(ax, t, "y")
    bins = np.linspace(scores.min(), scores.max(), 26)
    ax.hist(
        scores[~labels],
        bins=bins,
        color=t["series"][0],
        edgecolor=t["surface"],
        linewidth=1.5,
        label=f"good ({(~labels).sum()})",
    )
    ax.hist(
        scores[labels],
        bins=bins,
        color=t["series"][1],
        edgecolor=t["surface"],
        linewidth=1.5,
        label=f"defective ({labels.sum()})",
        alpha=0.9,
    )
    ax.set_xlabel("image anomaly score (max of the heatmap)", color=t["muted"], fontsize=9)
    ax.set_ylabel("test images", color=t["muted"], fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=t["text"])
    ax.set_title("Score distribution", color=t["text"], fontsize=10.5, loc="left", pad=10)

    title(
        fig,
        t,
        "Bottle test set: good vs defective photos",
        "Backend CPU model (bank 5,000). Every defective photo scores above every good one.",
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.13, wspace=0.22)
    save(fig, "bottle_scores", theme)


if __name__ == "__main__":
    for theme, t in THEMES.items():
        for make in (auroc_by_category, bank_tradeoff, threshold_rules, bottle_scores):
            make(t, theme)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
