#!/usr/bin/env python3
"""从 v2 实测结果目录自动生成报告与海报用矢量图（PDF + 300 DPI PNG）。

用法：
  python3 scripts/plot_results.py --results-dir local/v2_results --out-dir docs/report/figures
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 学术色板（色盲友好）
COLORS = {
    "E0": "#6C757D",
    "E5_v2": "#D95F02",
    "E2_v2": "#1F77B4",
    "E2_hard": "#2CA02C",
    "E_DPO": "#7B2CBF",
}

GROUPS = [
    ("E0", ["e0"]),
    ("E5_v2", ["e5_v2_s42", "e5_v2_s43"]),
    ("E2_v2", ["e2_v2_s42", "e2_v2_s43"]),
    ("E2_hard", ["e2_hard_s42"]),
    ("E_DPO", ["e_dpo_s42", "e_dpo_s43"]),
]

LABELS = {
    "E0": "E0\n(Base)",
    "E5_v2": "E5_v2\n(Unfiltered)",
    "E2_v2": "E2_v2\n(Filtered SFT)",
    "E2_hard": "E2_hard\n(Hard SFT)",
    "E_DPO": "E_DPO\n(Self-Gen DPO)",
}


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]


def load_ifeval(eval_dir: Path) -> tuple[float, float]:
    files = sorted(glob.glob(str(eval_dir / "ifeval" / "**" / "results_*.json"), recursive=True))
    if not files:
        return 0.0, 0.0
    d = load_json(Path(files[-1]))["results"]["ifeval"]
    return d["prompt_level_strict_acc,none"] * 100.0, d["prompt_level_loose_acc,none"] * 100.0


def distinct_4(texts: list[str]) -> float:
    grams: list[str] = []
    for t in texts:
        seq = "".join(CJK_RE.findall(t))
        for i in range(max(0, len(seq) - 3)):
            grams.append(seq[i : i + 4])
    return len(set(grams)) / max(1, len(grams))


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"saved {out_dir / stem}.pdf / .png")


def plot_fig1_main(res_dir: Path, out_dir: Path) -> None:
    """图 1：三轨主基准（zh-test v1.1 / zh-test-ood / English IFEval）strict 双 seed 对比。"""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    benches = [
        ("zh-test v1.1 (n=240)\nPrompt Strict (%)", "zh_v11", (75, 98)),
        ("zh-test-ood (n=300, 0% overlap)\nPrompt Strict (%)", "zh_ood", (40, 72)),
        ("English IFEval (n=541)\nPrompt Strict (%)", "ifeval", (66, 78)),
    ]

    for ax, (title, key, ylim) in zip(axes, benches):
        xs = np.arange(len(GROUPS))
        means = []
        seed_lists = []
        for name, tags in GROUPS:
            vals = []
            for t in tags:
                ed = res_dir / f"eval_{t}"
                if key == "ifeval":
                    vals.append(load_ifeval(ed)[0])
                else:
                    vals.append(load_json(ed / f"{key}_report.json")["strict_acc"] * 100.0)
            means.append(float(np.mean(vals)))
            seed_lists.append(vals)

        bars = ax.bar(
            xs,
            means,
            width=0.62,
            color=[COLORS[g[0]] for g in GROUPS],
            alpha=0.88,
            edgecolor="#222222",
            linewidth=0.6,
            zorder=3,
        )
        # 叠加每个 seed 实测点
        for i, vals in enumerate(seed_lists):
            if len(vals) > 1:
                offsets = np.linspace(-0.10, 0.10, len(vals))
                ax.scatter(
                    np.full(len(vals), xs[i]) + offsets,
                    vals,
                    color="#111111",
                    s=24,
                    zorder=5,
                    label="Individual seeds (42, 43)" if (i == 1 and key == "zh_v11") else None,
                )
        for bar, m, vals in zip(bars, means, seed_lists):
            top = max(m, max(vals))
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                top + (ylim[1] - ylim[0]) * 0.032,
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )
        ax.axhline(means[0], color=COLORS["E0"], linestyle=":", linewidth=1.1, zorder=2)
        ax.set_title(title, pad=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([LABELS[g[0]] for g in GROUPS], fontsize=8.3)
        ax.set_ylim(*ylim)
        if key == "zh_v11":
            ax.legend(loc="lower right", frameon=True, fontsize=8)

    fig.suptitle(
        "v2 Main Results across Chinese (v1.1 & OOD) and English IFEval (2-Seed Mean; E0 & E2_hard Single Run)",
        y=1.03,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_main_comparison")


def plot_fig2_ood_splits(res_dir: Path, ood_path: Path, out_dir: Path) -> None:
    """图 2：zh-test-ood 5 个子集（multi_2c / multi_3c / 3 类 held-out）strict 拆解。"""
    ood_src = {r["id"]: r["split"] for r in load_jsonl(ood_path)}
    splits = [
        ("multi_2c", "2-Constraint\nOOD (n=105)"),
        ("multi_3c", "3-Constraint\nOOD (n=105)"),
        ("heldout_no_digits", "Held-Out:\nno_digits (n=30)"),
        ("heldout_no_english", "Held-Out:\nno_english (n=30)"),
        ("heldout_separator", "Held-Out:\nseparator (n=30)"),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    n_g = len(GROUPS)
    x = np.arange(len(splits))
    w = 0.15

    for gi, (name, tags) in enumerate(GROUPS):
        sp_means = []
        for sp, _ in splits:
            seed_vals = []
            for t in tags:
                rows = load_jsonl(res_dir / f"eval_{t}" / "zh_ood_judged.jsonl")
                sub = [r["strict"] for r in rows if ood_src[r["id"]] == sp]
                seed_vals.append(sum(sub) / len(sub) * 100.0)
            sp_means.append(float(np.mean(seed_vals)))
        pos = x + (gi - (n_g - 1) / 2.0) * w
        bars = ax.bar(pos, sp_means, width=w, color=COLORS[name], alpha=0.9, label=name, edgecolor="#222222", linewidth=0.4, zorder=3)
        for bar, v in zip(bars, sp_means):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in splits], fontsize=9.2)
    ax.set_ylabel("Strict Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("zh-test-ood Breakdown: Multi-Constraint Composition & Unseen Constraints (2-Seed Mean; E0 & E2_hard Single Run)")
    ax.legend(ncol=5, loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_ood_splits")


def plot_fig3_type_heatmap(res_dir: Path, out_dir: Path) -> None:
    """图 3：各约束类型相对 E0 基座的 strict Δ 热力图（zh-test-ood 15 类）。"""
    e0_by = load_json(res_dir / "eval_e0" / "zh_ood_report.json")["by_type"]
    types = sorted(e0_by.keys())
    models = [("E5_v2", ["e5_v2_s42", "e5_v2_s43"]), ("E2_v2", ["e2_v2_s42", "e2_v2_s43"]), ("E2_hard", ["e2_hard_s42"]), ("E_DPO", ["e_dpo_s42", "e_dpo_s43"])]

    mat = np.zeros((len(types), len(models)))
    for mi, (_, tags) in enumerate(models):
        for ti, tp in enumerate(types):
            vals = [load_json(res_dir / f"eval_{t}" / "zh_ood_report.json")["by_type"][tp]["strict_acc"] * 100.0 for t in tags]
            mat[ti, mi] = float(np.mean(vals)) - e0_by[tp]["strict_acc"] * 100.0

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(mat, cmap="RdBu", vmin=-25, vmax=25, aspect="auto")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([m[0] for m in models], fontsize=9.5)
    ax.set_yticks(np.arange(len(types)))
    ax.set_yticklabels([f"{tp} (n={e0_by[tp]['n']})" for tp in types], fontsize=8.8)

    for i in range(len(types)):
        for j in range(len(models)):
            v = mat[i, j]
            color = "white" if abs(v) > 15 else "#111111"
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", color=color, fontsize=8.2, fontweight="bold" if abs(v) >= 8 else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Strict Accuracy Δ vs. E0 (pt)")
    ax.set_title("Per-Constraint Strict Δ vs. E0 on zh-test-ood (2-Seed Mean; E2_hard s42)")
    ax.grid(False)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_type_delta_heatmap")


def plot_fig4_quality(res_dir: Path, out_dir: Path) -> None:
    """图 4：防“格式刷”质量诊断（zh-test-ood 输出字数分布 + distinct-4）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1))
    names = [g[0] for g in GROUPS]
    len_lists = []
    d4_vals = []

    for name, tags in GROUPS:
        all_lens = []
        d4_seeds = []
        for t in tags:
            texts = [r["response"] for r in load_jsonl(res_dir / f"eval_{t}" / "zh_ood.jsonl")]
            all_lens.extend(len(x) for x in texts)
            d4_seeds.append(distinct_4(texts))
        len_lists.append(all_lens)
        d4_vals.append(float(np.mean(d4_seeds)))

    bp = ax1.boxplot(len_lists, tick_labels=names, patch_artist=True, showfliers=False, widths=0.52)
    for patch, name in zip(bp["boxes"], names):
        patch.set_facecolor(COLORS[name])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.5)
    ax1.set_ylabel("Response Length (chars)")
    ax1.set_title("zh-test-ood Response Length (2-Seed Pooled; E0 & E2_hard Single Run)")

    xs = np.arange(len(names))
    bars = ax2.bar(xs, d4_vals, width=0.55, color=[COLORS[n] for n in names], alpha=0.88, edgecolor="#222222", linewidth=0.6, zorder=3)
    for bar, v in zip(bars, d4_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0.65, 0.85)
    ax2.set_ylabel("CJK 4-gram Diversity (Distinct-4)")
    ax2.set_title("Lexical Diversity (2-Seed Mean; E0 & E2_hard Single Run)")

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_length_and_quality")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="local/v2_results")
    ap.add_argument("--ood-data", default="data/zh_test/zh_test_ood.jsonl")
    ap.add_argument("--out-dir", default="docs/report/figures")
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    plot_fig1_main(res_dir, out_dir)
    plot_fig2_ood_splits(res_dir, Path(args.ood_data), out_dir)
    plot_fig3_type_heatmap(res_dir, out_dir)
    plot_fig4_quality(res_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
