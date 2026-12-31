"""Generate publication-quality charts from verified training and evaluation JSONs."""

from __future__ import annotations

import json
import os


def _ensure_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#d4d0c7",
            "axes.linewidth": 0.8,
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#f7f6f2",
            "grid.color": "#e9e6de",
            "grid.linewidth": 0.7,
            "text.color": "#17171a",
            "axes.labelcolor": "#3d3b37",
            "xtick.color": "#3d3b37",
            "ytick.color": "#3d3b37",
        }
    )
    return plt


COLORS = {
    "base": "#94a3b8",
    "sft": "#b45309",
    "sft_grpo": "#0f4c81",
    "grpo_direct": "#166534",
    "sft_clean": "#0f4c81",
    "sft_clean_grpo": "#166534",
    "frontier": "#7c3aed",
}

LABELS = {
    "base": "Base (Qwen3-1.7B)",
    "sft": "SFT (Spider T1/T2)",
    "sft_grpo": "SFT + GRPO",
    "grpo_direct": "Direct RLVR (Base+GRPO)",
    "sft_clean": "SFT (Alias-Clean Spider)",
    "sft_clean_grpo": "SFT + GRPO (Alias-Clean)",
    "frontier": "Frontier API",
}


def make_ablation_chart(ablation_path: str, out_path: str) -> bool:
    if not os.path.exists(ablation_path):
        return False
    ab = json.load(open(ablation_path))
    results = ab.get("results", [])
    if not results:
        return False
    plt = _ensure_mpl()
    import numpy as np

    suite_name = ab.get("primary_suite", "spider_test")
    n = results[0].get("n", 0)
    metrics = [
        ("ex_pct", "Execution\nAccuracy (EX)"),
        ("format_pct", "Format\n(<sql> tag)"),
        ("syntax_pct", "Valid\nSyntax"),
        ("read_only_pct", "Read-Only\nSafe"),
        ("schema_pct", "Schema\nValid"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
    x = np.arange(len(metrics))
    w = 0.76 / max(1, len(results))
    for i, r in enumerate(results):
        key = r["variant"]
        vals = [r.get(m, 0.0) for m, _ in metrics]
        offsets = x + (i - (len(results) - 1) / 2.0) * w
        bars = ax.bar(
            offsets,
            vals,
            width=w * 0.92,
            color=COLORS.get(key, "#475569"),
            label=LABELS.get(key, key),
            zorder=3,
        )
        # 95% bootstrap CI error bar on EX only.
        if "ex_ci95" in r:
            lo, hi = r["ex_ci95"]
            ex_val = r["ex_pct"]
            ax.errorbar(
                offsets[0],
                ex_val,
                yerr=[[max(0.0, ex_val - lo)], [max(0.0, hi - ex_val)]],
                fmt="none",
                ecolor="#17171a",
                elinewidth=1.2,
                capsize=3.5,
                zorder=4,
            )
        for j, b in enumerate(bars):
            val = vals[j]
            y_pos = val + (3.2 if j == 0 and "ex_ci95" in r else 1.6)
            if j == 0 and "ex_ci95" in r:
                y_pos = max(y_pos, r["ex_ci95"][1] + 1.5)
            lbl_txt = "100%" if val == 100.0 else f"{val:.1f}%"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                min(y_pos, 108),
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=6.5 if val == 100.0 else 6.8,
                fontweight="bold" if j == 0 else "normal",
                color="#17171a",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"Text-to-SQL Ablation on Unseen Databases ({suite_name}, n={n}, 95% CI on EX)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2dfd7", loc="upper left", fontsize=8.8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return True


def make_training_curves_chart(
    sft_path: str = "reports/sft_train_metrics.json",
    grpo_path: str = "reports/grpo_train_metrics.json",
    grpo_direct_path: str = "reports/grpo_direct_metrics.json",
    out_path: str = "assets/training_curves.png",
) -> bool:
    has_sft = os.path.exists(sft_path)
    has_grpo = os.path.exists(grpo_path)
    has_direct = os.path.exists(grpo_direct_path)
    cols = int(has_sft) + int(has_grpo) + int(has_direct)
    if cols == 0:
        return False
    plt = _ensure_mpl()
    fig, axes = plt.subplots(1, cols, figsize=(5.2 * cols, 4.3), dpi=180)
    if cols == 1:
        axes = [axes]
    idx = 0

    if has_sft:
        ax = axes[idx]
        idx += 1
        d = json.load(open(sft_path))
        hist = d.get("log_history", [])
        tr_steps = [h["step"] for h in hist if "loss" in h]
        tr_loss = [h["loss"] for h in hist if "loss" in h]
        ev_steps = [h["step"] for h in hist if "eval_loss" in h]
        ev_loss = [h["eval_loss"] for h in hist if "eval_loss" in h]
        if tr_steps:
            ax.plot(tr_steps, tr_loss, color="#0f4c81", linewidth=2.0, label="Train loss (completion-only)")
        if ev_steps:
            ax.plot(
                ev_steps,
                ev_loss,
                color="#b45309",
                marker="o",
                markersize=5,
                linewidth=1.8,
                label="Val loss (held-out DBs)",
            )
        ax.set_title("SFT LoRA Loss Curve (Spider)", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#e2dfd7",
            fontsize=7.8,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=1,
        )

    for gpath, gtitle, gcolor in [
        (grpo_path, "GRPO on SFT (sft_grpo)", "#0f4c81"),
        (grpo_direct_path, "Direct RLVR on Base (grpo_direct)", "#166534"),
    ]:
        if not os.path.exists(gpath):
            continue
        ax = axes[idx]
        idx += 1
        d = json.load(open(gpath))
        hist = d.get("log_history", [])
        steps = [h["step"] for h in hist if "reward_mean" in h]
        rmean = [h["reward_mean"] for h in hist if "reward_mean" in h]
        exr = [h["ex_rate"] for h in hist if "ex_rate" in h]
        if steps:
            ax.plot(steps, rmean, color=gcolor, alpha=0.30, linewidth=1.1)
            win = min(5, max(1, len(rmean) // 4))
            sm = [
                sum(rmean[max(0, i - win + 1) : i + 1]) / len(rmean[max(0, i - win + 1) : i + 1])
                for i in range(len(rmean))
            ]
            ax.plot(steps, sm, color=gcolor, linewidth=2.1, label="Mean reward (smoothed)")
        ax.set_title(gtitle, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("GRPO Step")
        ax.set_ylabel("Mean Verifier Reward", color=gcolor)
        ax.grid(True, alpha=0.8)
        ax.spines["top"].set_visible(False)
        if exr and steps:
            ax2 = ax.twinx()
            win = min(5, max(1, len(exr) // 4))
            sm_ex = [
                sum(exr[max(0, i - win + 1) : i + 1]) / len(exr[max(0, i - win + 1) : i + 1]) * 100
                for i in range(len(exr))
            ]
            ax2.plot(steps, sm_ex, color="#b45309", linewidth=1.6, linestyle="--", label="Rollout EX% (smoothed)")
            ax2.set_ylabel("Rollout EX (%)", color="#b45309")
            ax2.set_ylim(0, 105)
            ax2.spines["top"].set_visible(False)
            l1, lb1 = ax.get_legend_handles_labels()
            l2, lb2 = ax2.get_legend_handles_labels()
            ax.legend(
                l1 + l2,
                lb1 + lb2,
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#e2dfd7",
                fontsize=7.6,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.17),
                ncol=2,
            )
        else:
            ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2dfd7", fontsize=8.0)

    plt.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return True


def make_difficulty_and_suite_chart(
    ablation_path: str = "reports/ablation_results.json",
    out_path: str = "assets/difficulty_breakdown.png",
) -> bool:
    if not os.path.exists(ablation_path):
        return False
    ab = json.load(open(ablation_path))
    results = ab.get("results", [])
    if not results or not any(r.get("by_difficulty") for r in results):
        return False
    plt = _ensure_mpl()
    import numpy as np

    suites = ab.get("suites", {})
    has_second = len(suites) > 1
    fig, axes = plt.subplots(1, 2 if has_second else 1, figsize=(10.8 if has_second else 6.6, 4.4), dpi=180)
    if not has_second:
        axes = [axes]

    ax = axes[0]
    diffs = [d for d in ("easy", "medium", "hard") if any(d in r.get("by_difficulty", {}) for r in results)]
    x = np.arange(len(diffs))
    w = 0.74 / max(1, len(results))
    for i, r in enumerate(results):
        vals = [r["by_difficulty"].get(d, {}).get("ex_pct", 0.0) for d in diffs]
        offs = x + (i - (len(results) - 1) / 2.0) * w
        bars = ax.bar(offs, vals, width=w * 0.92, color=COLORS.get(r["variant"], "#475569"), label=LABELS.get(r["variant"], r["variant"]), zorder=3)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    xlabels = []
    for d in diffs:
        nd = results[0]["by_difficulty"].get(d, {}).get("n", 0)
        xlabels.append(f"{d.capitalize()}\n(n={nd})")
    ax.set_xticklabels(xlabels, fontsize=9.2)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Execution Accuracy (%)")
    ax.set_title(f"EX by Difficulty ({ab.get('primary_suite', 'primary')})", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2dfd7", fontsize=8.0)

    if has_second:
        ax2 = axes[1]
        snames = list(suites.keys())
        variants = [r["variant"] for r in results]
        x2 = np.arange(len(snames))
        w2 = 0.72 / max(1, len(variants))
        for i, v in enumerate(variants):
            vals = []
            for sn in snames:
                found = [rr for rr in suites[sn]["results"] if rr["variant"] == v]
                vals.append(found[0]["ex_pct"] if found else 0.0)
            offs = x2 + (i - (len(variants) - 1) / 2.0) * w2
            bars = ax2.bar(offs, vals, width=w2 * 0.92, color=COLORS.get(v, "#475569"), label=LABELS.get(v, v), zorder=3)
            for b, val in zip(bars, vals, strict=True):
                ax2.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"{sn}\n(n={suites[sn]['n']})" for sn in snames], fontsize=9.0)
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("Execution Accuracy (%)")
        ax2.set_title("Cross-Suite Generalization (Real vs OOD Synthetic)", fontsize=11, fontweight="bold", pad=10)
        ax2.grid(axis="y", zorder=0)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")
    return True


def main() -> None:
    make_ablation_chart("reports/ablation_results.json", "assets/ablation_spider.png")
    make_training_curves_chart(
        "reports/sft_train_metrics.json",
        "reports/grpo_train_metrics.json",
        "reports/grpo_direct_metrics.json",
        "assets/training_curves.png",
    )
    make_difficulty_and_suite_chart(
        "reports/ablation_results.json", "assets/difficulty_breakdown.png"
    )


if __name__ == "__main__":
    main()
