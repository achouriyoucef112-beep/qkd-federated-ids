"""Publication-quality figures for the QKD-secured federated IDS.

Design rules applied to every figure (consistent visual system):
  * one validated categorical palette, assigned in a fixed order
    (colour follows the method, never its rank),
  * the proposed method / FedAvg / the full model is the emphasised series
    (accent blue); comparators are drawn in a recessive grey or the next slots,
  * thin marks, solid hairline grid, no top/right spines, legends whenever
    there are >= 2 series and selective direct labels (never a number on
    every point),
  * metrics that saturate near 100 % are shown on *zoomed* axes (dot plots /
    error-rate panels) so that differences between strong methods are visible,
  * one y-scale per panel (small multiples instead of dual axes),
  * every figure is saved as PNG (300 dpi) and as vector PDF for the paper.

All figures are written to disk (Agg backend, no display required).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

# --------------------------------------------------------------------------
# Visual system
# --------------------------------------------------------------------------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
ACCENT = PALETTE[0]
MUTED_SERIES = "#b5b3ab"          # recessive grey for comparators
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
GOOD = "#0ca30c"
CRITICAL = "#d03b3b"
BLUE_RAMP = ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

METRIC_LABELS = {
    "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
    "f1": "F1-score", "far": "False alarm rate", "auc": "AUC",
    "attack_precision": "Attack precision", "attack_recall": "Attack recall (DR)",
    "attack_f1": "Attack F1", "macro_f1": "Macro F1",
}
LOWER_IS_BETTER = {"far"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.facecolor": SURFACE,
    "axes.titlecolor": INK,
    "figure.facecolor": SURFACE,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "savefig.dpi": 300,
})


def _style_axes(ax, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.8)


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=SURFACE)
    root, ext = os.path.splitext(path)
    if ext.lower() == ".png":
        fig.savefig(root + ".pdf", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _suptitle(fig, title: str, subtitle: Optional[str] = None) -> None:
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.0)
    if subtitle:
        fig.text(0.01, 0.955, subtitle, ha="left", va="top", fontsize=9.5, color=INK_2,
                 transform=fig.transFigure)


def _pct(v: float, nd: int = 2) -> str:
    return f"{100.0 * v:.{nd}f}%"


def series_color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


# --------------------------------------------------------------------------
# 1. Training curves (VAE / CNN-AE)
# --------------------------------------------------------------------------
def plot_training_loss(
    history: Sequence[float],
    path: str,
    title: str,
    ylabel: str = "Loss",
    color: str = ACCENT,
    label: str = "Training loss",
) -> None:
    """Per-epoch loss curve with the first / best / last epochs labelled."""
    if not history:
        return
    h = np.asarray(history, dtype=float)
    ep = np.arange(1, len(h) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.fill_between(ep, h, h.min() - 0.02 * (h.max() - h.min() + 1e-12), color=color, alpha=0.08,
                    linewidth=0)
    ax.plot(ep, h, color=color, label=label)
    best = int(np.argmin(h))
    for idx, txt, off in [(0, "start", (8, 0)), (best, "min", (0, 10)), (len(h) - 1, "final", (0, 10))]:
        ax.plot(ep[idx], h[idx], "o", ms=6, color=color, mec=SURFACE, mew=1.5, zorder=3)
        ax.annotate(f"{txt}: {h[idx]:.4g}", (ep[idx], h[idx]), textcoords="offset points",
                    xytext=off, ha="left" if idx == 0 else "center", va="bottom",
                    fontsize=8.5, color=INK_2)
        if idx == best and best == len(h) - 1:
            break
    if h.max() / max(h.min(), 1e-12) > 20:
        ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlim(0.5, len(h) + 0.5)
    _style_axes(ax)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------
# 2. Federated learning dynamics of the proposed model
# --------------------------------------------------------------------------
def plot_fl_performance(history: List[Dict], path: str, best_round: Optional[int] = None,
                        qber_threshold: float = 0.11) -> None:
    """Small multiples (one y-scale each): accuracy, F1, AUC, FAR, loss, QBER."""
    if not history:
        return
    rounds = np.array([h["round"] for h in history])

    def col(key):
        return np.array([np.nan if h.get(key) is None else float(h[key]) for h in history], dtype=float)

    panels = [
        ("accuracy", "Accuracy (%)", True),
        ("f1", "F1-score (%)", True),
        ("auc", "AUC (%)", True),
        ("far", "False alarm rate (%) - lower is better", True),
        ("train_loss", "Client training loss", False),
        ("mean_qber", "QKD channel QBER", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
    for ax, (key, ylabel, pct) in zip(axes.ravel(), panels):
        y = col(key)
        if not np.isfinite(y).any():
            ax.set_visible(False)
            continue
        scale = 100.0 if pct else 1.0
        ax.plot(rounds, scale * y, color=ACCENT, marker="o", ms=4.5, mec=SURFACE, mew=1.2,
                label="Test")
        vkey = f"val_{key}"
        if pct and vkey in history[0]:
            ax.plot(rounds, scale * col(vkey), color=PALETTE[1], marker="s", ms=4, mec=SURFACE,
                    mew=1.2, label="Validation", alpha=0.9)
        if key == "mean_qber":
            ax.axhline(qber_threshold, color=CRITICAL, linewidth=1.0)
            ax.text(rounds[0], qber_threshold, "  abort threshold", va="bottom", ha="left",
                    fontsize=8, color=CRITICAL)
            ax.set_ylim(0, max(qber_threshold * 1.4, np.nanmax(y) * 1.2))
        if best_round is not None:
            ax.axvline(best_round, color=INK_MUTED, linewidth=0.9)
        # label the final (or selected) value only
        sel = int(np.where(rounds == best_round)[0][0]) if best_round in rounds else len(rounds) - 1
        if np.isfinite(y[sel]):
            txt = f"{scale * y[sel]:.2f}" if pct else f"{y[sel]:.4f}"
            ax.annotate(txt, (rounds[sel], scale * y[sel]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8.5, color=INK, fontweight="bold")
        ax.set_title(ylabel, loc="left", fontsize=10)
        ax.set_xlabel("Communication round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style_axes(ax)
    handles = [Line2D([], [], color=ACCENT, marker="o", label="Test (global model)"),
               Line2D([], [], color=PALETTE[1], marker="s", label="Validation (model selection)")]
    if best_round is not None:
        handles.append(Line2D([], [], color=INK_MUTED, linewidth=0.9,
                              label=f"Selected round ({best_round})"))
    _suptitle(fig, "Federated training of the proposed model (FedAvg + QKD)")
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.965))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, path)


# --------------------------------------------------------------------------
# 3. Class balancing
# --------------------------------------------------------------------------
def plot_balancing(
    counts_before: Sequence[int],
    counts_after: Sequence[int],
    path: str,
    class_names: Optional[Sequence[str]] = None,
) -> None:
    """Per class: real samples vs VAE-synthesised samples (stacked horizontal bars)."""
    before = np.asarray(counts_before, dtype=float)
    after = np.asarray(counts_after, dtype=float)
    synth = np.maximum(after - before, 0)
    n = len(before)
    names = list(class_names) if class_names is not None else [f"Class {i}" for i in range(n)]
    y = np.arange(n)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.75 * n))
    h = min(0.5, 0.6)
    ax.barh(y, before, height=h, color=ACCENT, label="Real (train split)")
    ax.barh(y, synth, left=before, height=h, color=PALETTE[1], label="VAE synthetic",
            edgecolor=SURFACE, linewidth=2)
    xmax = after.max()
    for yi, b, s in zip(y, before, synth):
        txt = f"{int(b):,}" + (f"  +{int(s):,} synthetic" if s > 0 else "")
        ax.text(b + s + 0.01 * xmax, yi, txt, va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, xmax * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel("Training samples")
    _style_axes(ax, grid_axis="x")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    imb_b = before.max() / max(before.min(), 1)
    imb_a = after.max() / max(after.min(), 1)
    ax.set_title(f"Class balance before / after VAE balancing   "
                 f"(imbalance ratio {imb_b:.1f}:1 → {imb_a:.1f}:1)", loc="left", pad=26)
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------
# 4. Confusion matrix
# --------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, path: str, class_names: Optional[Sequence[str]] = None,
                   title: str = "Confusion matrix") -> None:
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(np.asarray(y_true), np.asarray(y_pred))
    n = cm.shape[0]
    names = list(class_names) if class_names is not None else [str(i) for i in range(n)]
    row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    size = 1.6 + 1.0 * n if n > 2 else 4.6
    fig, ax = plt.subplots(figsize=(size + 1.0, size))
    im = ax.imshow(row, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            c = "white" if row[i, j] > 0.55 else INK
            ax.text(j, i, f"{cm[i, j]:,}\n{100 * row[i, j]:.2f}%", ha="center", va="center",
                    fontsize=10 if n <= 4 else 7.5, color=c,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=0 if n <= 4 else 45, ha="center" if n <= 4 else "right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row-normalised rate", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    _save(fig, path)


def plot_confusion_grid(results: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str,
                        class_names: Optional[Sequence[str]] = None,
                        title: str = "Confusion matrices") -> None:
    """Small multiples of row-normalised confusion matrices (binary task)."""
    from sklearn.metrics import confusion_matrix

    items = list(results.items())
    k = len(items)
    ncol = min(3, k)
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 3.2 * nrow), squeeze=False)
    for ax in axes.ravel()[k:]:
        ax.set_visible(False)
    for ax, (name, (yt, yp)) in zip(axes.ravel(), items):
        cm = confusion_matrix(yt, yp)
        n = cm.shape[0]
        row = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(row, cmap=SEQ_CMAP, vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{cm[i, j]:,}\n{100 * row[i, j]:.2f}%", ha="center", va="center",
                        fontsize=8, color="white" if row[i, j] > 0.55 else INK)
        names = list(class_names) if class_names is not None else [str(i) for i in range(n)]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(names, fontsize=8)
        ax.set_yticklabels(names, fontsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        errs = int(cm.sum() - np.trace(cm))
        ax.set_title(f"{name}\n{errs:,} errors", fontsize=9.5, loc="left",
                     color=ACCENT if name.lower().startswith("proposed") else INK)
    _suptitle(fig, title)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


# --------------------------------------------------------------------------
# 5. ROC curves
# --------------------------------------------------------------------------
def plot_roc_curves(results: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str,
                    class_names: Optional[Sequence[str]] = None,
                    highlight: str = "Proposed", title: Optional[str] = None) -> None:
    """ROC on a linear axis + a log-FPR zoom of the low false-alarm region.

    ``results`` maps a method name to ``(y_true, probabilities[N, C])``.
    For a multi-class task only the first entry is drawn, one curve per class.
    """
    from sklearn.metrics import roc_auc_score, roc_curve

    first_probs = next(iter(results.values()))[1]
    n_classes = np.asarray(first_probs).shape[1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    curves = []
    if n_classes == 2:
        others = [k for k in results if k != highlight]
        order = others + ([highlight] if highlight in results else [])
        for name in order:
            y, p = results[name]
            p = np.asarray(p)
            if not np.isfinite(p).all():
                continue
            fpr, tpr, _ = roc_curve(y, p[:, 1])
            try:
                auc = roc_auc_score(y, p[:, 1])
            except Exception:
                auc = float("nan")
            is_h = name == highlight
            # PALETTE[0] is reserved for the highlighted method, even with many baselines
            color = ACCENT if is_h else series_color(1 + others.index(name) % (len(PALETTE) - 1))
            curves.append((name, fpr, tpr, auc, color, is_h))
    else:
        name, (y, p) = next(iter(results.items()))
        names = list(class_names) if class_names is not None else [str(c) for c in range(n_classes)]
        for c in range(n_classes):
            yb = (np.asarray(y) == c).astype(int)
            if yb.sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(yb, np.asarray(p)[:, c])
            auc = roc_auc_score(yb, np.asarray(p)[:, c])
            curves.append((names[c], fpr, tpr, auc, series_color(c), False))
    for ax, zoom in ((ax1, False), (ax2, True)):
        for name, fpr, tpr, auc, color, is_h in curves:
            lw = 2.4 if is_h else 1.5
            x = np.clip(fpr, 1e-5, 1) if zoom else fpr
            ax.plot(x, tpr, color=color, linewidth=lw, zorder=3 if is_h else 2,
                    label=f"{name} (AUC = {auc:.5f})")
        if zoom:
            ax.set_xscale("log")
            ax.set_xlim(1e-4, 1)
            good = sorted(curves, key=lambda c: -c[3])[:3]   # zoom on the 3 strongest curves
            lo = min(np.interp(1e-4, c[1], c[2]) for c in good) if good else 0.9
            ax.set_ylim(max(0.0, lo - 0.02), 1.002)
            ax.set_title("Zoom: low false-positive region (log scale)", loc="left")
            ax.set_xlabel("False positive rate (log)")
        else:
            ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
            ax.set_xlim(-0.01, 1)
            ax.set_ylim(0, 1.01)
            ax.set_title(title or "ROC curve", loc="left")
            ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        _style_axes(ax)
    ax1.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------------------
# 7. Federated aggregation comparison (convergence curves)
# --------------------------------------------------------------------------
def plot_fl_curves(histories: Dict[str, List[Dict]], path: str, highlight: str = "FedAvg",
                   metrics: Sequence[str] = ("accuracy", "f1", "far"),
                   title: str = "Convergence of federated aggregation strategies") -> None:
    """Test metric per round for every aggregation rule (small multiples)."""
    names = list(histories)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.4 * len(metrics), 4.0), squeeze=False)
    axes = axes.ravel()
    for ax, m in zip(axes, metrics):
        finals = []
        for i, name in enumerate(names):
            h = histories[name]
            if not h:
                continue
            r = np.array([x["round"] for x in h])
            v = 100.0 * np.array([float(x.get(m, np.nan)) for x in h])
            is_h = name == highlight
            ax.plot(r, v, color=series_color(i), linewidth=2.6 if is_h else 1.6,
                    marker=MARKERS[i % len(MARKERS)], ms=5 if is_h else 4, mec=SURFACE, mew=1,
                    zorder=4 if is_h else 2, label=name, alpha=1.0 if is_h else 0.9)
            finals.append(v[np.isfinite(v)])
        allv = np.concatenate(finals) if finals else np.array([0, 100])
        # zoom to the converged region (ignore the warm-up rounds)
        tail = np.concatenate([f[len(f) // 4:] for f in finals if len(f)])
        lo, hi = np.nanpercentile(tail, 1), np.nanpercentile(tail, 99)
        pad = max(0.15 * (hi - lo), 0.02)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"{METRIC_LABELS.get(m, m)} (%)" + ("  ↓ better" if m in LOWER_IS_BETTER else ""),
                     loc="left", fontsize=10)
        ax.set_xlabel("Communication round")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    _suptitle(fig, title)
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.005, 0.95),
               fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _save(fig, path)


# --------------------------------------------------------------------------
# 8. Figures of the revision (page width 7.2 in, text 7 to 9 pt)
# --------------------------------------------------------------------------
REVISION_RC = {"font.size": 8, "axes.titlesize": 9, "axes.titleweight": "normal", "axes.labelsize": 8,
               "xtick.labelsize": 7, "ytick.labelsize": 8, "legend.fontsize": 7.5, "lines.linewidth": 1.6}
COMPARATOR = "#6f6d66"


def _revision(fn):
    def wrapped(*args, **kwargs):
        with plt.rc_context(REVISION_RC):
            return fn(*args, **kwargs)
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


def _letter(ax, letter: str, dx: float = 0.0) -> None:
    ax.text(dx, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom", color=INK)


@_revision
def plot_seed_dots(panels: List[Dict], methods: List[str], path: str, highlight: str, xlabel: str) -> None:
    """One panel per protocol: a light dot per seed, the mean as a bold tick. Rows = methods."""
    fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 0.8 + 0.24 * len(methods)), sharey=True, squeeze=False)
    y = {m: len(methods) - 1 - i for i, m in enumerate(methods)}
    for k, (ax, panel) in enumerate(zip(axes[0], panels)):
        for m, values in panel["values"].items():
            v = 100.0 * np.asarray(values, dtype=float)
            focal = m == highlight
            color = ACCENT if focal else COMPARATOR
            ax.plot(v, np.full(len(v), y[m]), "o", ms=3.6, color=color, alpha=0.45, mec="none")
            ax.plot([v.mean()], [y[m]], "|", ms=11, mew=2.4, color=color)
        low = np.concatenate([np.atleast_1d(v) for v in panel["values"].values()]) * 100
        if "xmin" in panel:
            ax.set_xlim(panel["xmin"], low.max() + 0.06 * (low.max() - panel["xmin"]))
            for m, values in panel["values"].items():
                if 100 * np.mean(values) < panel["xmin"]:
                    ax.annotate(f"{100 * np.mean(values):.1f}", (panel["xmin"], y[m]), xytext=(8, 0),
                                textcoords="offset points", va="center", fontsize=7, color=INK_2)
                    ax.annotate("", (panel["xmin"], y[m]), xytext=(7, 0), textcoords="offset points",
                                arrowprops=dict(arrowstyle="->", color=INK_2, lw=0.8))
        else:
            ax.margins(x=0.06)
        ax.set_title(panel["title"], loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(xlabel)
        _style_axes(ax)
        ax.tick_params(axis="y", length=0)
    axes[0][0].set_yticks(list(y.values()))
    axes[0][0].set_yticklabels(list(y))
    axes[0][0].set_ylim(-0.7, len(methods) - 0.3)
    for label in axes[0][0].get_yticklabels():
        if label.get_text() == highlight:
            label.set_color(ACCENT)
    fig.tight_layout(w_pad=0.8)
    _save(fig, path)


@_revision
def plot_differences(panels: List[Dict], path: str, xlabel: str) -> None:
    """Paired differences with their 95 % interval; zero = no change. One panel per question.

    ``clear`` (filled mark): the difference stays significant after the Holm adjustment.
    """
    panels = [p for p in panels if p["rows"]]
    if not panels:
        return
    rows = [len(p["rows"]) for p in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 0.55 * len(panels) + 0.27 * sum(rows) + 0.35), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": [r + 0.6 for r in rows]})
    for k, (ax, panel) in enumerate(zip(axes[:, 0], panels)):
        n = len(panel["rows"])
        for i, r in enumerate(panel["rows"]):
            yy = n - 1 - i
            clear = r["clear"]
            color = INK if clear else COMPARATOR
            ax.plot([100 * r["low"], 100 * r["high"]], [yy, yy], "-", color=color, lw=1.4, solid_capstyle="butt")
            ax.plot([100 * r["mean"]], [yy], "o", ms=5, color=color if clear else SURFACE, mec=color, mew=1.2)
        ax.axvline(0, color=ACCENT, lw=1.0, zorder=1)
        ax.set_yticks(range(n - 1, -1, -1))
        ax.set_yticklabels([r["label"] for r in panel["rows"]])
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_title(panel["title"], loc="left")
        _style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
    axes[-1, 0].set_xlabel(xlabel)
    fig.tight_layout(h_pad=0.6)
    _save(fig, path)


@_revision
def plot_fixed_far(rows: Dict[str, List[Tuple[float, float, float]]], path: str, highlight: str, title: str) -> None:
    """Detection rate at fixed false alarm rates: (target FAR, mean, std) per method."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    names, width = list(rows), 0.8 / max(len(rows), 1)
    for i, name in enumerate(names):
        pts = rows[name]
        x = np.arange(len(pts)) + (i - (len(names) - 1) / 2) * width
        focal = name == highlight
        ax.errorbar(x, [100 * p[1] for p in pts], yerr=[100 * p[2] for p in pts], fmt=MARKERS[i % len(MARKERS)], ms=5,
                    color=ACCENT if focal else COMPARATOR, mfc=ACCENT if focal else SURFACE, elinewidth=1.0,
                    capsize=0, label=name)
    pts = next(iter(rows.values()))
    ax.set_xticks(range(len(pts)))
    ax.set_xticklabels([f"FAR = {100 * p[0]:g} %" for p in pts])
    ax.set_ylabel("Attack detection rate (%)")
    ax.set_title(title, loc="left")
    _style_axes(ax, grid_axis="y")
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handletextpad=0.4)
    fig.tight_layout()
    _save(fig, path)


@_revision
def plot_finite_key(curves: Dict[float, Tuple[np.ndarray, np.ndarray]], detection: Dict, path: str) -> None:
    """a: secret bits per session against the block size. b: old rule and finite-key session under interception."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ramp = ["#0d366b", "#2a78d6", "#6da7ec"]
    for (tol, (x, v)), color, ls in zip(sorted(curves.items()), ramp, ("-", "--", "-.")):
        ok = v > 0
        a1.plot(x[ok], v[ok], color=color, ls=ls, label=f"{100 * tol:g} %")
    a1.plot([8e2, 2e5], [512, 512], color=INK_2, lw=0.8)
    a1.text(1.5e3, 560, "512 needed", ha="left", va="bottom", fontsize=7, color=INK_2)
    a1.axvline(1280, color=CRITICAL, lw=1.0)
    a1.text(1280 * 1.15, 2.2e6, "1,280 pulses:\n0 secret bits", ha="left", va="top", fontsize=7,
            color=CRITICAL)
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlim(8e2, 1.3e7)
    a1.set_ylim(40, 4e6)
    a1.set_xlabel("Detected pulses per session")
    a1.set_ylabel("Provably secret bits per session")
    a1.legend(title="Tolerated error rate", loc="lower right", bbox_to_anchor=(1.0, 0.0), title_fontsize=7.5)
    f = 100 * np.asarray(detection["fraction"])
    a2.plot(f, detection["old"], color=COMPARATOR, marker="s", ms=4, ls="--", label="1,280 pulses,\n11 % rule")
    a2.plot(f, detection["new"], color=ACCENT, marker="o", ms=4, label="400,000 pulses, 20 km,\nfinite key, 3 % tolerance")
    a2.set_xlabel("Pulses intercepted by Eve (%)")
    a2.set_ylabel("Sessions accepted (%)")
    a2.set_ylim(-4, 108)
    a2.legend(loc="upper right", labelspacing=0.9)
    for ax, letter in ((a1, "a"), (a2, "b")):
        _style_axes(ax)
        _letter(ax, letter, -0.14)
    fig.tight_layout(w_pad=1.6)
    _save(fig, path)


@_revision
def plot_security(rows: List[Dict], path: str, qber_tolerance: float = 0.03) -> None:
    """Error rate of the key exchange, updates that reached the server, and the resulting detector.

    A quantity that does not exist is written "n/a", never drawn as zero: no error rate without a
    quantum channel, no detection metric when every update was rejected.
    """
    n = len(rows)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.75 + 0.27 * n), sharey=True,
                             gridspec_kw={"width_ratios": [1.1, 1, 1.1]})
    a1, a2, a3 = axes
    for yy, r in zip(y, rows):
        color = INK if r["deployable"] else CRITICAL
        if r["mean_qber"] is None:
            a1.text(100 * qber_tolerance + 1, yy, "n/a", va="center", fontsize=7, color=INK_2)
        else:
            a1.plot([100 * r["mean_qber"]], [yy], "o", ms=5, color=color)
        a2.barh(yy, 100 * r["accepted_share"], height=0.5, color=ACCENT)
        if r["accepted_share"] == 0:
            a2.text(2, yy, "0", va="center", fontsize=7, color=CRITICAL)
        if r["deployable"]:
            v = 100 * np.asarray(r["macro_f1"], dtype=float)
            a3.plot(v, np.full(len(v), yy), "o", ms=3.6, color=INK, alpha=0.45, mec="none")
            a3.plot([v.mean()], [yy], "|", ms=11, mew=2.2, color=INK)
    done = np.concatenate([np.asarray(r["macro_f1"], dtype=float) for r in rows if r["deployable"]]) * 100
    pad = max(0.3, 0.12 * (done.max() - done.min()))
    a3.set_xlim(done.min() - pad, done.max() + pad)
    for yy, r in zip(y, rows):
        if not r["deployable"]:
            a3.text(done.min() - 0.7 * pad, yy, "n/a: no usable model", va="center", fontsize=7, color=CRITICAL)
    a1.axvline(100 * qber_tolerance, color=CRITICAL, lw=1.0)
    a1.text(100 * qber_tolerance + 1, n - 2, f"abort above {100 * qber_tolerance:g} %", fontsize=7, color=CRITICAL,
            va="center")
    a1.set_xlim(0, 28)
    a2.set_xlim(0, 105)
    a1.set_yticks(y)
    a1.set_yticklabels([r["label"] for r in rows])
    a1.set_ylim(-0.6, n - 0.4)
    for ax, title, xlabel, letter in ((a1, "Key exchange", "Error rate, QBER (%)", "a"),
                                      (a2, "Updates aggregated", "Share of planned (%)", "b"),
                                      (a3, "Final model", "Macro F1, test split (%)", "c")):
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        _style_axes(ax, grid_axis="x")
        ax.tick_params(axis="y", length=0)
        _letter(ax, letter, -0.03)
    fig.tight_layout(w_pad=1.2)
    _save(fig, path)
