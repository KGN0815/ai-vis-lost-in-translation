"""Generate 6 publication-grade 300 DPI PNG + editable SVG scientific figures
for the PRISM Phase II report, Jupyter notebook, and final presentation slides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image

JA_FONT_PATH = Path("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf")
JA_FONT = FontProperties(fname=str(JA_FONT_PATH), size=7.8) if JA_FONT_PATH.exists() else None

from common import (
    ALL_LANGS,
    DEEP_LANGS,
    FAIRLADY_ID,
    FIGURES_DIR,
    LANG_META,
    RESULTS_DIR,
    SCRIPT_COLORS,
    load_rgb_image,
)

# Clean crisp scientific aesthetic (light canvas for universal slides/print/PDF legibility!)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Noto Sans CJK JP", "IPAexGothic"],
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "legend.frameon": True,
    "legend.facecolor": "#f8fafc",
    "legend.edgecolor": "#cbd5e1",
    "svg.fonttype": "none",
})

METHOD_LABELS = {
    "latent_ig": "Latent Patch IG (ViT)",
    "chefer_map": "Chefer-MAP Attention",
    "pixel_ig": "Pixel IG (16×16)",
    "grid_lime": "Grid LIME (8×8)",
    "random": "Random Baseline",
}
METHOD_COLORS = {
    "latent_ig": "#0ea5e9",
    "chefer_map": "#8b5cf6",
    "pixel_ig": "#10b981",
    "grid_lime": "#f59e0b",
    "random": "#94a3b8",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES_DIR / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[05] Saved {name}.png & .svg")


def fig1_offset_alignment_and_ablation(ls: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)
    langs = ls["languages"]
    x = np.array([l["text_vis_offset_dot"] for l in langs])
    y = np.array([l["match_cos_delta"] for l in langs])
    scripts = [l["script"] for l in langs]
    colors = [SCRIPT_COLORS[s] for s in scripts]

    ax1.axhline(0, color="#94a3b8", lw=0.9, ls="--", zorder=1)
    ax1.axvline(0, color="#94a3b8", lw=0.9, ls="--", zorder=1)
    # Identity y=x reference
    lim = [-0.012, 0.032]
    ax1.plot(lim, lim, color="#cbd5e1", lw=1.1, ls=":", label="y = x (100% geometric)", zorder=1)
    # OLS trend
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 0.002, x.max() + 0.002, 50)
    ax1.plot(xs, slope * xs + intercept, color="#0f172a", lw=1.6, alpha=0.8,
             label=f"Linear fit (r = {ls['offset_alignment_discovery']['dot_vs_match_pearson_r']:.3f})", zorder=2)

    for s_name, s_col in SCRIPT_COLORS.items():
        m = [i for i, sc in enumerate(scripts) if sc == s_name]
        if m:
            ax1.scatter(x[m], y[m], c=s_col, s=58, edgecolors="#0f172a", linewidths=0.6, label=s_name, zorder=3)

    highlight = {"ja", "ko", "ar", "en", "fr", "hi", "zh", "de", "ru", "th", "mi", "quz"}
    offsets_lbl = {
        "ja": (6, -3), "ko": (6, 4), "ar": (6, -10), "en": (6, -9),
        "fr": (6, -4), "hi": (-18, -12), "zh": (6, -10), "de": (6, 3),
        "ru": (6, 3), "th": (6, 2), "mi": (-22, 6), "quz": (-26, 4),
    }
    for i, l in enumerate(langs):
        c = l["code"]
        if c in highlight:
            dx, dy = offsets_lbl.get(c, (5, 4))
            ax1.annotate(c.upper(), (x[i], y[i]), xytext=(dx, dy), textcoords="offset points",
                         fontsize=8, fontweight="bold", color="#0f172a")

    ax1.set_title("A. Centroid Alignment Explains 80.4% of Locale Boost", fontsize=10.8)
    ax1.set_xlabel(r"Cross-Modal Centroid Dot Product  $(\mu_{T,L}-\bar{\mu}_T)\cdot(\mu_{V,L}-\bar{\mu}_V)$")
    ax1.set_ylabel("Phase I Matching-Locale Cosine Advantage (Δ)")
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=7.5, ncol=2, loc="upper left")

    # Panel B: Held-out causal centroid shift alpha sweep (1800 fit / 1800 test)
    cs = ls["centroid_shift_ablation"]
    alphas = [r["alpha"] for r in cs]
    r1_all = [r["mean_r1"] * 100 for r in cs]
    r1_ja = [r["ja_r1"] * 100 for r in cs]
    md = [r["mean_match_delta"] for r in cs]

    ax2_r = ax2.twinx()
    l1 = ax2.plot(alphas, r1_all, marker="o", lw=2.3, color="#0284c7", label="Mean Recall@1 (36 langs, %)")
    l2 = ax2.plot(alphas, r1_ja, marker="s", lw=2.3, color="#0d9488", label="Japanese Recall@1 (%)")
    l3 = ax2_r.plot(alphas, md, marker="^", lw=2.3, ls="--", color="#e11d48", label="Matching-Locale Δ (cosine)")

    for a, jv, mv in zip(alphas, r1_ja, md):
        if a in (0.0, 0.75, 1.0):
            ax2.annotate(f"{jv:.1f}%", (a, jv), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=8, fontweight="bold", color="#0f766e")
            ax2_r.annotate(f"{mv:+.4f}", (a, mv), xytext=(0, -13), textcoords="offset points",
                           ha="center", fontsize=8, fontweight="bold", color="#be123c")

    ax2.set_title("B. Held-Out Causal Offset Removal (1,800 Test)", fontsize=10.8)
    ax2.set_xlabel("Language-Offset Subtraction Strength α")
    ax2.set_ylabel("Held-Out Retrieval Recall@1 (%)", color="#0369a1")
    ax2_r.set_ylabel("Matching-Locale Cosine Advantage (Δ)", color="#be123c")
    ax2.set_ylim(35.5, 46.0)
    ax2_r.set_ylim(-0.001, 0.0155)
    ax2.grid(True, alpha=0.6)
    lines = l1 + l2 + l3
    ax2.legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="center right")

    fig.tight_layout(w_pad=3.0)
    save_fig(fig, "fig1_offset_alignment_and_ablation")


def fig2_cone_collapse_and_tokenizer(ls: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=300)
    langs = ls["languages"]
    aniso = np.array([l["anisotropy"] for l in langs])
    r1 = np.array([l["r1"] * 100 for l in langs])
    fert = np.array([l["tokens_per_word"] for l in langs])
    gaps = np.array([l["modality_gap_l2"] for l in langs])
    scripts = [l["script"] for l in langs]

    for s_name, s_col in SCRIPT_COLORS.items():
        m = [i for i, sc in enumerate(scripts) if sc == s_name]
        if m:
            ax1.scatter(aniso[m], r1[m], c=s_col, s=(gaps[m] - 0.7) * 260 + 40,
                        alpha=0.9, edgecolors="#0f172a", linewidths=0.6, label=s_name)
    for i, l in enumerate(langs):
        if l["code"] in ("de", "fr", "en", "ru", "ja", "zh", "ko", "ar", "hi", "sw", "quz", "mi", "bn", "te"):
            ax1.annotate(l["code"].upper(), (aniso[i], r1[i]), xytext=(5, 3),
                         textcoords="offset points", fontsize=7.8, fontweight="bold")
    ax1.set_title(f"A. Cone Collapse Predicts Multilingual Retrieval (ρ = {ls['cross_language_correlations']['anisotropy_vs_r1_spearman']:.3f})")
    ax1.set_xlabel("Within-Language Cone Anisotropy (Mean Pairwise Cosine, 3,600 Images)")
    ax1.set_ylabel("Retrieval Recall@1 (%)")
    ax1.grid(True, alpha=0.6)
    ax1.legend(fontsize=7.8, loc="upper right", title="Script Family", title_fontsize=8)

    # Panel B: Tokenizer fertility vs Recall@1 + inset variance decomposition
    for s_name, s_col in SCRIPT_COLORS.items():
        m = [i for i, sc in enumerate(scripts) if sc == s_name]
        if m:
            ax2.scatter(fert[m], r1[m], c=s_col, s=58, alpha=0.9, edgecolors="#0f172a", linewidths=0.6)
    fert_off = {"de": (6, 4), "fr": (-20, 4), "ru": (8, -6), "en": (6, 2), "hi": (6, 2), "sw": (6, 2), "mi": (6, 2)}
    for i, l in enumerate(langs):
        if l["code"] in ("de", "fr", "en", "ru", "ja", "zh", "ko", "ar", "hi", "th", "sw", "quz", "mi"):
            dx, dy = fert_off.get(l["code"], (5, 3))
            ax2.annotate(l["code"].upper(), (fert[i], r1[i]), xytext=(dx, dy),
                         textcoords="offset points", fontsize=7.8, fontweight="bold")
    ax2.set_title(f"B. Gemma Tokenizer Fertility vs Retrieval (ρ = {ls['cross_language_correlations']['fertility_vs_r1_spearman']:.3f})")
    ax2.set_xlabel("Mean SentencePiece Tokens per Whitespace Word")
    ax2.set_ylabel("Retrieval Recall@1 (%)")
    ax2.grid(True, alpha=0.6)

    vd = ls["variance_decomposition"]
    box_txt = (
        f"3,600 × 36 Embedding Variance:\n"
        f"• Image semantics: {vd['image_semantic_pct']:.1f}%\n"
        f"• Language identity: {vd['language_identity_pct']:.1f}%\n"
        f"• Image × Lang residual: {vd['interaction_residual_pct']:.1f}%"
    )
    ax2.text(0.97, 0.96, box_txt, transform=ax2.transAxes, ha="right", va="top",
             fontsize=8.0, bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#94a3b8"))

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_cone_collapse_and_tokenizer")


def fig3_layer_trajectory(lt: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=300)
    tl = lt["text_layers"]
    vl = lt["vision_layers"]
    layers = [r["layer"] for r in tl]

    # Panel A: Text Encoder L0..L12
    ax = axes[0]
    ax_r = ax.twinx()
    p1 = ax.plot(layers, [r["lang_probe_acc_pos_last"] * 100 for r in tl], marker="o", lw=2.0, color="#8b5cf6", label="Lang-ID Probe (pos −1, %)")
    p2 = ax.plot(layers, [r["logit_lens_r1"] * 100 for r in tl], marker="s", lw=2.2, color="#0284c7", label="Logit Lens R@1 (%)")
    p3 = ax_r.plot(layers, [r["logit_lens_match_delta"] for r in tl], marker="^", lw=2.0, ls="--", color="#e11d48", label="Matching-Locale Δ")
    ax.axvspan(9.6, 12.3, color="#fef3c7", alpha=0.55, zorder=0)
    ax.set_title("A. Text Transformer (L0 → L12)")
    ax.set_xlabel("Text Layer")
    ax.set_ylabel("Accuracy / Recall@1 (%)")
    ax_r.set_ylabel("Matching-Locale Δ", color="#be123c")
    ax.set_xticks(range(0, 13, 2))
    ax.grid(True, alpha=0.5)
    lns = p1 + p2 + p3
    ax.legend(lns, [x.get_label() for x in lns], fontsize=7.3, loc="center left")

    # Panel B: Vision Encoder L0..L12
    ax = axes[1]
    ax_r = ax.twinx()
    q1 = ax.plot(layers, [r["r1_360"] * 100 for r in vl], marker="s", lw=2.2, color="#0d9488", label="Vision Logit Lens R@1 (360-way, %)")
    q2 = ax_r.plot(layers, [r["match_delta"] for r in vl], marker="^", lw=2.2, ls="--", color="#e11d48", label="Matching-Locale Δ")
    ax_r.axhline(0, color="#94a3b8", lw=0.8, ls=":")
    ax.axvspan(10.5, 12.3, color="#fce7f3", alpha=0.55, zorder=0)
    ax.set_title("B. Vision Transformer (L0 → L12)")
    ax.set_xlabel("Vision Layer")
    ax.set_ylabel("Vision Logit Lens R@1 (%)", color="#0f766e")
    ax_r.set_ylabel("Matching-Locale Δ", color="#be123c")
    ax.set_xticks(range(0, 13, 2))
    ax.grid(True, alpha=0.5)
    lns = q1 + q2
    ax.legend(lns, [x.get_label() for x in lns], fontsize=7.5, loc="upper left")

    # Panel C: Fairlady Z inside Vision Layers L0..L12
    ax = axes[2]
    fl_en = [r["fairlady_en_cos"] for r in vl]
    fl_ja = [r["fairlady_ja_cos"] for r in vl]
    ax.plot(layers, fl_ja, marker="o", lw=2.4, color="#176b8c", label="Japanese captions (Fairlady Z)")
    ax.plot(layers, fl_en, marker="s", lw=2.4, color="#d98242", label="English captions (white car)")
    ax.fill_between(layers, fl_en, fl_ja, where=[j >= e for j, e in zip(fl_ja, fl_en)],
                    color="#176b8c", alpha=0.14, interpolate=True)
    ax.fill_between(layers, fl_en, fl_ja, where=[j < e for j, e in zip(fl_ja, fl_en)],
                    color="#d98242", alpha=0.18, interpolate=True)
    ax.annotate("L9: EN beats JA\n(generic car)", xy=(9, fl_en[9]), xytext=(2.4, 0.092),
                arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.2), fontsize=8, fontweight="bold", color="#b45309")
    ax.annotate("L11–L12:\nJA surges +0.054", xy=(11.5, 0.145), xytext=(5.5, 0.132),
                arrowprops=dict(arrowstyle="->", color="#176b8c", lw=1.2), fontsize=8, fontweight="bold", color="#176b8c")
    ax.set_title("C. Fairlady Z Gap Born in Vision L11–L12")
    ax.set_xlabel("Vision Layer")
    ax.set_ylabel("Cosine Similarity with Final Text")
    ax.set_xticks(range(0, 13, 2))
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig3_layer_trajectory")


def fig4_map_heads_and_constellation(ls: dict[str, Any], lt: dict[str, Any]) -> None:
    fig = plt.figure(figsize=(13.6, 5.4), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22)

    # Left: 3x4 MAP Pooling Heads grid (sqrt-scaled so both emergent register patches & foreground show!)
    gs_left = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=gs[0], hspace=0.38, wspace=0.18)
    for h_i, h in enumerate(lt["map_heads"]):
        ax = fig.add_subplot(gs_left[h_i // 4, h_i % 4])
        m = np.sqrt(np.maximum(np.array(h["mean_map_16x16"]), 0.0))
        ax.imshow(m, cmap="magma", interpolation="bilinear")
        ax.set_title(f"H{h_i} · H={h['mean_entropy_norm']:.2f}", fontsize=7.6, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.text(0.28, 0.965, "A. All 12 MAP Vision Pooling Heads — Emergent ViT Register Patches",
             ha="center", fontsize=10.6, fontweight="bold")

    # Right: Layer-12 36-language constellation
    ax_r = fig.add_subplot(gs[1])
    c12 = lt["constellation_layers"][12]
    coords = np.array(c12["coords_2d"])
    for a, b, sim in c12["edges"]:
        ax_r.plot([coords[a, 0], coords[b, 0]], [coords[a, 1], coords[b, 1]],
                  color="#cbd5e1", lw=0.8, alpha=0.75, zorder=1)
    for s_name, s_col in SCRIPT_COLORS.items():
        idx = [i for i, l in enumerate(ALL_LANGS) if LANG_META[l]["script"] == s_name]
        if idx:
            ax_r.scatter(coords[idx, 0], coords[idx, 1], c=s_col, s=72, edgecolors="#0f172a",
                         linewidths=0.65, label=s_name, zorder=3)
    const_off = {"sv": (5, 5), "da": (6, -2), "no": (-16, -9), "ja": (5, 4), "zh": (-16, -8)}
    for i, l in enumerate(ALL_LANGS):
        dx, dy = const_off.get(l, (4, 3))
        ax_r.annotate(l, (coords[i, 0], coords[i, 1]), xytext=(dx, dy), textcoords="offset points",
                      fontsize=7.6, fontweight="bold" if l in DEEP_LANGS else "normal",
                      color="#0f172a" if l in DEEP_LANGS else "#475569", zorder=4)
    ax_r.set_title(f"B. Layer-12 Multilingual Centroid Constellation ({sum(c12['evr_2d'])*100:.1f}% Var)")
    ax_r.set_xlabel(f"PC1 ({c12['evr_2d'][0]*100:.1f}%)")
    ax_r.set_ylabel(f"PC2 ({c12['evr_2d'][1]*100:.1f}%)")
    ax_r.grid(True, alpha=0.45)
    ax_r.legend(fontsize=7.6, ncol=2, loc="lower left")

    save_fig(fig, "fig4_map_heads_and_constellation")


def fig5_faithfulness_benchmark(ms: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=300)
    fracs_pct = [f * 100 for f in ms["fracs"]]

    # Panel A: Deletion curves (Blur fill — cleaner OOD check, with Gray dashed!)
    ax = axes[0]
    for m in ["latent_ig", "chefer_map", "pixel_ig", "grid_lime", "random"]:
        ys_g = ms["curves"]["gray"]["del"]["all"][m]
        ys_b = ms["curves"]["blur"]["del"]["all"][m]
        ls_style = "--" if m == "random" else "-"
        ax.plot(fracs_pct, ys_b, marker="o", ms=4, lw=2.1, ls=ls_style, color=METHOD_COLORS[m],
                label=f"{METHOD_LABELS[m]}")
        ax.plot(fracs_pct, ys_g, lw=1.0, ls=":", alpha=0.55, color=METHOD_COLORS[m])
    ax.set_title("A. Progressive Deletion (Lower = Better)\nSolid: Blur fill · Dotted: Gray fill")
    ax.set_xlabel("Top-Attributed Area Removed (%)")
    ax.set_ylabel("Mean Cosine Similarity (360 Random Targets)")
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel B: Insertion curves
    ax = axes[1]
    for m in ["latent_ig", "chefer_map", "pixel_ig", "grid_lime", "random"]:
        ys_g = ms["curves"]["gray"]["ins"]["all"][m]
        ys_b = ms["curves"]["blur"]["ins"]["all"][m]
        ls_style = "--" if m == "random" else "-"
        ax.plot(fracs_pct, ys_b, marker="o", ms=4, lw=2.1, ls=ls_style, color=METHOD_COLORS[m],
                label=f"{METHOD_LABELS[m]}")
        ax.plot(fracs_pct, ys_g, lw=1.0, ls=":", alpha=0.55, color=METHOD_COLORS[m])
    ax.set_title("B. Progressive Insertion (Higher = Better)\nSolid: Blur base · Dotted: Gray base")
    ax.set_xlabel("Top-Attributed Area Revealed (%)")
    ax.set_ylabel("Mean Cosine Similarity (360 Random Targets)")
    ax.grid(True, alpha=0.5)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel C: 4x4 Method Agreement Matrix
    ax = axes[2]
    mat = np.array(ms["method_agreement_matrix"])
    short = ["Latent IG", "Chefer-MAP", "Pixel IG", "Grid LIME"]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(short, rotation=22, ha="right", fontsize=8.5)
    ax.set_yticklabels(short, fontsize=8.5)
    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color="white" if val > 0.55 else "#0f172a")
    ax.set_title("C. Method Agreement Matrix\n(Median Spatial Spearman ρ, n=360)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig5_faithfulness_benchmark")


def fig6_fairlady_and_counterfactuals(cf: dict[str, Any]) -> None:
    fl_case = json.load((RESULTS_DIR / "microscope_cases" / f"case_{FAIRLADY_ID}.json").open())
    img = load_rgb_image(FAIRLADY_ID).resize((256, 256))
    img_arr = np.asarray(img) / 255.0

    m_ja = np.array(fl_case["deep"]["ja"]["maps"]["latent_ig"])
    m_en = np.array(fl_case["deep"]["en"]["maps"]["latent_ig"])
    # Clip at 96.5th percentile so a single border register patch doesn't wash out the car body!
    s_ja = np.clip(m_ja / max(np.percentile(np.abs(m_ja), 96.5), 1e-6), -1.0, 1.0)
    s_en = np.clip(m_en / max(np.percentile(np.abs(m_en), 96.5), 1e-6), -1.0, 1.0)
    diff = np.clip(s_ja - s_en, -1.2, 1.2)

    fig = plt.figure(figsize=(14.4, 6.6), dpi=300)
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.05], hspace=0.52)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[0], width_ratios=[1.0, 1.0, 1.0, 1.15], wspace=0.56)

    # Row 1: Fairlady Latent Patch IG (JA, EN, Divergence JA-EN) + Token LOTO Bars
    panels = [
        ("Fairlady Z · Japanese Latent Patch IG\n(cos=0.1877, Rank 1)", s_ja, "RdYlBu_r"),
        ("Fairlady Z · English Latent Patch IG\n(cos=0.1404, Rank 1)", s_en, "RdYlBu_r"),
        ("Spatial Divergence (JA − EN)\nBlue=JA stronger · Orange=EN stronger", diff, "RdBu"),
    ]
    for idx, (title, mp, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(img_arr)
        vmax = max(float(np.abs(mp).max()), 0.1)
        ax.imshow(mp, cmap=cmap, norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
                  alpha=0.56, extent=(0, 256, 256, 0), interpolation="bilinear")
        ax.set_title(title, fontsize=8.8)
        ax.axis("off")

    # Top-right: Token LOTO top tokens (EN vs JA) using genuine Japanese .ttf font!
    ax_tok = fig.add_subplot(gs_top[0, 3])
    ja_gloss = {
        "フェ": "Fe-", "アレ": "-arle-", "ディ": "-dy", "z": "Z",
        "展示": "display", "室内": "indoor", "白い": "white",
        "カー": "car", "ンテージ": "-ntage", "ビ": "vi-", "されている": "is",
    }
    ja_toks = sorted(fl_case["deep"]["ja"]["tokens"], key=lambda t: -abs(t["loto"]))[:5]
    en_toks = sorted(fl_case["deep"]["en"]["tokens"], key=lambda t: -abs(t["loto"]))[:5]
    def fmt_ja(s: str) -> str:
        s = s.strip()
        g = ja_gloss.get(s)
        return f"JA: {s} ({g})" if g else f"JA: {s}"
    labels = [fmt_ja(t["display"]) for t in ja_toks] + [f"EN: {t['display'].strip()}" for t in en_toks]
    vals = [t["loto"] for t in ja_toks] + [t["loto"] for t in en_toks]
    cols = ["#176b8c"] * len(ja_toks) + ["#d98242"] * len(en_toks)
    y_pos = np.arange(len(labels))
    ax_tok.barh(y_pos, vals, color=cols, height=0.68)
    ax_tok.axvline(0, color="#475569", lw=0.8)
    ax_tok.set_yticks(y_pos)
    ax_tok.set_yticklabels(labels, fontproperties=JA_FONT if JA_FONT else None, fontsize=7.8)
    ax_tok.invert_yaxis()
    ax_tok.set_title("Top Caption Token LOTO Drops", fontsize=8.8)
    ax_tok.set_xlabel("Cosine Drop on Removal")
    ax_tok.grid(True, axis="x", alpha=0.5)

    # Row 2 spanning full width: 8-Case Controlled Counterfactual Dumbbell Chart
    ax_cf = fig.add_subplot(gs[1, 0])
    cases = cf["cases"]
    y_c = np.arange(len(cases))
    for i, c in enumerate(cases):
        o_en = c["conditions"]["original"]["en"]["cosine"]
        o_lo = c["conditions"]["original"]["local"]["cosine"]
        s_en = c["conditions"]["specific"]["en"]["cosine"]
        s_lo = c["conditions"]["specific"]["local"]["cosine"]
        ax_cf.plot([o_en, s_en], [i - 0.14, i - 0.14], color="#d98242", lw=2.2, alpha=0.85)
        ax_cf.scatter([o_en], [i - 0.14], color="white", edgecolors="#d98242", lw=1.8, s=46, zorder=4,
                      label="Original EN" if i == 0 else None)
        ax_cf.scatter([s_en], [i - 0.14], color="#d98242", s=54, zorder=5,
                      label="Matched Specific EN" if i == 0 else None)

        ax_cf.plot([o_lo, s_lo], [i + 0.14, i + 0.14], color="#176b8c", lw=2.2, alpha=0.85)
        ax_cf.scatter([o_lo], [i + 0.14], color="white", edgecolors="#176b8c", lw=1.8, s=46, zorder=4,
                      label="Original Local" if i == 0 else None)
        ax_cf.scatter([s_lo], [i + 0.14], color="#176b8c", s=54, zorder=5,
                      label="Matched Specific Local" if i == 0 else None)

    ax_cf.set_yticks(y_c)
    ax_cf.set_yticklabels([f"{c['title'].split('—')[0].strip()} ({c['local_lang'].upper()})" for c in cases], fontsize=8.4)
    ax_cf.invert_yaxis()
    ax_cf.set_xlabel("SigLIP 2 Cosine Similarity (Open circle = Original XM3600 caption · Filled = Matched Specific Parallel Prompt)")
    ax_cf.set_title("Controlled Parallel-Translation & Specificity Probes Across 8 Cultural Spotlight Cases", fontsize=10, pad=22)
    ax_cf.grid(True, axis="x", alpha=0.5)
    ax_cf.legend(ncol=4, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=True)

    save_fig(fig, "fig6_fairlady_and_counterfactuals")


def fig7_circuit_anatomy(cr: dict[str, Any]) -> None:
    """Dual-Encoder 48-Block Causal Circuit Butterfly + Specialization Quadrant."""
    fig = plt.figure(figsize=(15.4, 6.0), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.08, 1.28], wspace=0.36)

    layers_12 = np.arange(1, 13)
    t_ab = cr["text_circuits"]["ablations"]
    v_ab = cr["vision_circuits"]["ablations"]
    t_dla = {d["component"]: d for d in cr["text_circuits"]["dla"]}

    t_attn_md = np.array([r["match_delta_drop"] for r in t_ab if r["kind"] == "attn"])
    t_mlp_md = np.array([r["match_delta_drop"] for r in t_ab if r["kind"] == "mlp"])
    t_attn_dla = np.array([t_dla[f"attn_{l}"]["match_delta_contrib"] for l in range(1, 13)])
    t_mlp_dla = np.array([t_dla[f"mlp_{l}"]["match_delta_contrib"] for l in range(1, 13)])

    v_attn_md = np.array([r["match_delta_drop"] for r in v_ab if r["kind"] == "attn"])
    v_mlp_md = np.array([r["match_delta_drop"] for r in v_ab if r["kind"] == "mlp"])

    # Panel A: Text Transformer Butterfly (Attn left vs MLP right) + Linearized DLA diamonds!
    ax1 = fig.add_subplot(gs[0])
    ax1.barh(layers_12, -t_attn_md * 1000, height=0.62, color="#0284c7", alpha=0.88, label="Causal ATTN (left)")
    ax1.barh(layers_12, t_mlp_md * 1000, height=0.62, color="#d97706", alpha=0.88, label="Causal MLP (right)")
    ax1.scatter(-t_attn_dla * 1000, layers_12, marker="D", s=34, color="#0f172a", edgecolors="white", lw=0.9, zorder=5, label="Linear DLA (diamond)")
    ax1.scatter(t_mlp_dla * 1000, layers_12, marker="D", s=34, color="#0f172a", edgecolors="white", lw=0.9, zorder=5)
    ax1.axvline(0, color="#334155", lw=1.1)
    ax1.set_yticks(layers_12)
    ax1.set_yticklabels([f"L{l:02d}" for l in layers_12], fontsize=8.5, fontweight="bold")
    ax1.set_ylim(12.75, 0.25)
    ax1.set_xlim(-12.8, 5.2)
    ax1.set_xticks([-10, -5, 0, 5])
    ax1.set_xticklabels(["+10", "+5", "0", "+5"])
    ax1.set_xlabel("Matching-Locale Δ Drop (×10⁻³ cos)\n← Self-Attention | MLP →")
    ax1.set_title("A. Text Circuits: ATTN L10 Writes 47% of Bias", fontsize=10.2, pad=30)
    ax1.grid(True, axis="x", alpha=0.5)
    ax1.annotate("ATTN L01\n<pad> gateway\n(−62pt R@1)", xy=(-10.8, 1.0), xytext=(-12.3, 3.8),
                 arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.2), fontsize=7.5, fontweight="bold", color="#0369a1")
    ax1.annotate("ATTN L10: −47% bias\n& +0.73pt R@1 GAIN!\n(DLA +5.39 ≈ Causal +5.17)", xy=(-5.2, 10.0), xytext=(-12.3, 7.2),
                 arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.3), fontsize=7.3, fontweight="bold", color="#be123c",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#fda4af", lw=0.9))
    ax1.legend(fontsize=6.9, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=3, handletextpad=0.3, columnspacing=0.6)

    # Panel B: Vision Transformer Butterfly (Attn left vs MLP right)
    ax2 = fig.add_subplot(gs[1])
    ax2.barh(layers_12, -v_attn_md * 1000, height=0.62, color="#7c3aed", alpha=0.86, label="Causal Vision ATTN (left)")
    ax2.barh(layers_12, v_mlp_md * 1000, height=0.62, color="#e11d48", alpha=0.86, label="Causal Vision MLP (right)")
    ax2.axvline(0, color="#334155", lw=1.1)
    ax2.set_yticks(layers_12)
    ax2.set_yticklabels([f"L{l:02d}" for l in layers_12], fontsize=8.5, fontweight="bold")
    ax2.set_ylim(12.75, 0.25)
    ax2.set_xlim(-11.2, 13.8)
    ax2.set_xticks([-8, -4, 0, 4, 8, 12])
    ax2.set_xticklabels(["+8", "+4", "0", "+4", "+8", "+12"])
    ax2.set_xlabel("Matching-Locale Δ Drop (×10⁻³ cos)\n← Self-Attention | MLP →")
    ax2.set_title("B. Vision Circuits: MLP L12 Drives Fairlady", fontsize=10.2, pad=30)
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.annotate("MLP L01\nEarly bottleneck\n(−43.4pt R@1)", xy=(8.84, 1.0), xytext=(5.6, 4.7),
                 arrowprops=dict(arrowstyle="->", color="#9f1239", lw=1.2), fontsize=7.4, fontweight="bold", color="#9f1239")
    ax2.annotate("ATTN L10–12:\nAblating GAINS\n+1.7–2.3pt R@1", xy=(-2.4, 11.2), xytext=(-10.8, 7.7),
                 arrowprops=dict(arrowstyle="->", color="#6d28d9", lw=1.2), fontsize=7.2, fontweight="bold", color="#6d28d9")
    ax2.annotate("MLP L12:\n−45% bias &\n−104% Fairlady!", xy=(5.0, 12.0), xytext=(6.0, 9.6),
                 arrowprops=dict(arrowstyle="->", color="#be123c", lw=1.3), fontsize=7.3, fontweight="bold", color="#be123c",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#fda4af", lw=0.9))
    ax2.legend(fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, handletextpad=0.4, columnspacing=0.8)

    # Panel C: Causal Specialization Quadrant (All 48 Blocks)
    ax3 = fig.add_subplot(gs[2])
    ax3.axvspan(-3.4, 0.0, color="#ecfdf5", alpha=0.72, zorder=0)
    ax3.axvline(0, color="#0f766e", lw=1.1, ls="--", zorder=1)
    ax3.axhline(0, color="#94a3b8", lw=0.9, ls=":", zorder=1)

    style_map = {
        ("text", "attn"): ("#0284c7", "o", "Text ATTN"),
        ("text", "mlp"): ("#d97706", "D", "Text MLP"),
        ("vision", "attn"): ("#7c3aed", "s", "Vision ATTN"),
        ("vision", "mlp"): ("#e11d48", "^", "Vision MLP"),
    }
    seen_leg = set()
    all_pts = [("text", r) for r in t_ab] + [("vision", r) for r in v_ab]
    for enc, r in all_pts:
        col, mk, lbl = style_map[(enc, r["kind"])]
        x = r["r1_drop"] * 100.0
        y = r["match_delta_drop"] * 1000.0
        sz = 42 + min(abs(r["fairlady_gap_drop"]) * 2400, 155)
        ax3.scatter([x], [y], c=col, marker=mk, s=sz, alpha=0.9, edgecolors="#0f172a", lw=0.7,
                    label=lbl if lbl not in seen_leg else None, zorder=3)
        seen_leg.add(lbl)

    annots = [
        ("T-ATTN L10\n(Pure Locale Circuit!)", -0.73, 5.17, (-2.8, 8.6), "#0284c7"),
        ("V-MLP L12\n(Fairlady 104%)", 4.35, 4.96, (12.5, 4.4), "#be123c"),
        ("T-ATTN L12", 7.24, 0.57, (16.0, 2.0), "#0284c7"),
        ("V-ATTN L12", -2.28, 2.40, (-3.1, 0.4), "#6d28d9"),
        ("V-MLP L01", 43.35, 8.84, (13.0, 9.7), "#9f1239"),
        ("T-ATTN L01", 61.95, 10.84, (18.0, 11.5), "#0369a1"),
        ("V-MLP L09", 1.87, 5.69, (3.2, 7.9), "#e11d48"),
    ]
    for txt, px, py, tx, col in annots:
        ax3.annotate(txt, xy=(px, py), xytext=tx,
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
                     fontsize=7.3, fontweight="bold", color=col, zorder=6)

    ax3.set_xscale("symlog", linthresh=3.0)
    ax3.set_xlim(-3.5, 105)
    ax3.set_ylim(-2.3, 12.6)
    ax3.set_xticks([-2, 0, 2, 5, 15, 50])
    ax3.set_xticklabels(["−2", "0", "+2", "+5", "+15", "+50"])
    ax3.set_xlabel("Semantic Necessity: R@1 Drop on Ablation (pt, symlog)\n← Ablation IMPROVES R@1 | Ablation HURTS R@1 →")
    ax3.set_ylabel("Locale-Bias Causality: Δ Drop (×10⁻³ cos)")
    ax3.set_title("C. All 48 Blocks: Semantic vs. Locale Role", fontsize=10.2, pad=30)
    ax3.grid(True, alpha=0.45)
    ax3.legend(fontsize=6.9, loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=4,
               handletextpad=0.25, columnspacing=0.6, markerscale=0.65)
    ax3.text(0.03, 0.97, "Marker size ∝ |Fairlady Δ|", transform=ax3.transAxes, ha="left", va="top",
             fontsize=7.3, color="#475569", style="italic")

    save_fig(fig, "fig7_circuit_anatomy")


def fig8_register_knockout(cr: dict[str, Any]) -> None:
    """Emergent 17.7x ViT Register Patch Outliers & Causal MAP Knock-Out Plot Twist."""
    ra = cr["register_analysis"]
    fl_case = json.loads((RESULTS_DIR / "microscope_cases" / f"case_{FAIRLADY_ID}.json").open().read())

    fig = plt.figure(figsize=(15.4, 5.6), dpi=300)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.24, 1.08], wspace=0.44)

    # Panel A: 16x16 ViT L12 Patch L2 Norm (log2 ratio over median) + log-y bimodal histogram!
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[2.25, 1.05], hspace=0.38)
    ax_norm = fig.add_subplot(gs_a[0])
    norm_16 = np.array(ra["mean_patch_norm_16x16"])
    med = ra["median_patch_l2_norm"]
    log_ratio = np.log2(np.maximum(norm_16 / med, 0.5))
    im = ax_norm.imshow(log_ratio, cmap="inferno", interpolation="nearest", vmin=0.0, vmax=4.2)
    for rank_i, (r, c) in enumerate(ra["top16_register_coords"][:8], start=1):
        ax_norm.add_patch(plt.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#38bdf8", lw=1.4))
        if rank_i <= 4:
            ax_norm.text(c, r, str(rank_i), ha="center", va="center", color="#ffffff", fontsize=6.5, fontweight="bold")
    ax_norm.set_title(f"A. ViT L12 Patch L2 Norm (Max {ra['max_to_median_norm_ratio']:.1f}× Med!)", fontsize=9.8, pad=6)
    ax_norm.set_xticks([0, 7, 15]); ax_norm.set_yticks([0, 7, 15])
    cb = fig.colorbar(im, ax=ax_norm, fraction=0.046, pad=0.04)
    cb.set_label("log₂(Norm / Med)", fontsize=7.6)
    cb.ax.tick_params(labelsize=7.5)

    ax_hist = fig.add_subplot(gs_a[1])
    flat_n = norm_16.ravel()
    bins = np.linspace(30, 900, 32)
    ax_hist.hist(flat_n[flat_n < 120], bins=bins, color="#64748b", alpha=0.88, label="Normal (~50)")
    ax_hist.hist(flat_n[flat_n >= 120], bins=bins, color="#f97316", alpha=0.95, label="Register outliers (→877)")
    ax_hist.axvline(med, color="#0f172a", lw=1.1, ls="--")
    ax_hist.set_yscale("log")
    ax_hist.set_ylim(0.7, 350)
    ax_hist.set_xlabel("Mean ViT L12 Patch L2 Norm (360 imgs)", fontsize=8.2)
    ax_hist.set_ylabel("Patches (log)", fontsize=8.0)
    ax_hist.legend(fontsize=6.9, loc="upper right")
    ax_hist.grid(True, alpha=0.4)

    # Panel B: Causal MAP-Head Register Knock-Out Curve
    ax_ko = fig.add_subplot(gs[1])
    kc = ra["knockout_curve"]
    ks = [d["k_masked"] for d in kc]
    reg_r1 = [d["reg_r1"] * 100 for d in kc]
    rnd_r1 = [d["rand_r1"] * 100 for d in kc]
    attn_rem = [d["attn_mass_removed"] * 100 for d in kc]

    ax_ko.fill_between(ks, rnd_r1, reg_r1, color="#10b981", alpha=0.16, label="Net causal gain over random")
    ax_ko.plot(ks, reg_r1, marker="o", lw=2.5, color="#0d9488", label="Knock out Top-k Register Sinks")
    ax_ko.plot(ks, rnd_r1, marker="s", lw=2.0, ls="--", color="#64748b", label="Knock out k Random Normal Patches")
    ax_ko.axhline(reg_r1[0], color="#94a3b8", lw=0.9, ls=":")

    ax_top = ax_ko.twiny()
    ax_top.set_xlim(-1.5, 34.0)
    ax_ko.set_xlim(-1.5, 34.0)
    tick_idx = [0, 3, 4, 6, 8]  # k = 0, 4, 8, 16, 32 -> 0%, 23%, 33%, 41%, 47%
    ax_top.set_xticks([ks[i] for i in tick_idx])
    ax_top.set_xticklabels([f"{attn_rem[i]:.0f}%" for i in tick_idx], fontsize=8.0, color="#be123c")
    ax_top.set_xlabel("% of Total MAP Pooling Attention Removed", fontsize=8.4, color="#be123c", labelpad=5)

    ax_ko.annotate("Plot Twist: Removing 46.5%\nof MAP attention IMPROVES\nRecall@1 (+0.89 pt)!",
                   xy=(32, reg_r1[-1]), xytext=(9.5, 62.38),
                   arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.3),
                   fontsize=7.9, fontweight="bold", color="#0f766e",
                   bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdfa", edgecolor="#5eead4"))
    ax_ko.annotate("Random: 61.99%", xy=(32, rnd_r1[-1]), xytext=(19.5, 61.78),
                   arrowprops=dict(arrowstyle="->", color="#475569", lw=1.1),
                   fontsize=7.7, fontweight="bold", color="#475569")

    ax_ko.set_ylim(61.68, 63.48)
    ax_ko.set_xlabel("Number of Patches Masked in MAP Head (k / 256)")
    ax_ko.set_ylabel("360-Way Multilingual Recall@1 (%)")
    ax_ko.set_title("B. Causal MAP Knock-Out: Sinks, Not Memory", fontsize=10.2, pad=26)
    ax_ko.grid(True, alpha=0.5)
    ax_ko.legend(fontsize=7.2, loc="upper left")

    # Panel C: Concentration Bar + Fairlady Raw vs Register-Suppressed
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.1, 1.35], hspace=0.45)
    ax_bar = fig.add_subplot(gs_c[0])
    xa = ra["xai_register_audit"]
    b_lbls = ["MAP Attention", "Chefer-MAP", "Latent Patch IG", "Pixel IG"]
    b_vals = [xa["top16_map_attn_pct"], xa["top16_chefer_mass_pct"], xa["top16_latent_ig_mass_pct"], xa["top16_pixel_ig_mass_pct"]]
    b_cols = ["#f97316", "#8b5cf6", "#0284c7", "#10b981"]
    yp = np.arange(len(b_lbls))
    ax_bar.barh(yp, b_vals, color=b_cols, height=0.62)
    ax_bar.axvline(6.25, color="#e11d48", lw=1.3, ls="--", label="Uniform (6.25% area)")
    for y_i, v in enumerate(b_vals):
        tx = 7.4 if v < 6.25 else v + 1.0
        ax_bar.text(tx, y_i, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax_bar.set_yticks(yp); ax_bar.set_yticklabels(b_lbls, fontsize=8.2)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 50)
    ax_bar.set_xlabel("% Total Mass in Top-16 Register Slots", fontsize=8.2)
    ax_bar.set_title("C. Signal Siphoned Into 6.25% Border Area", fontsize=9.8)
    ax_bar.legend(fontsize=7.0, loc="lower right")
    ax_bar.grid(True, axis="x", alpha=0.45)

    gs_fl = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_c[1], wspace=0.14)
    fl_img = np.asarray(load_rgb_image(FAIRLADY_ID).resize((256, 256))) / 255.0
    m_ja = np.array(fl_case["deep"]["ja"]["maps"]["latent_ig"])
    m_sup = m_ja.copy().ravel()
    m_sup[ra["top16_register_indices"]] = 0.0
    m_sup = m_sup.reshape(16, 16)
    for idx_sub, (ttl, mp) in enumerate([("Raw Latent IG (JA)", m_ja), ("Register-Suppressed", m_sup)]):
        ax_f = fig.add_subplot(gs_fl[0, idx_sub])
        ax_f.imshow(fl_img)
        vmax = max(float(np.percentile(np.abs(mp), 98)), 1e-6)
        ax_f.imshow(np.clip(mp, -vmax, vmax), cmap="RdYlBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
                    alpha=0.58, extent=(0, 256, 256, 0), interpolation="bilinear")
        if idx_sub == 0:
            # Ring the glaring top-right border register spike at (3, 15) so the eye sees it immediately!
            ax_f.add_patch(plt.Circle((248, 56), 17, fill=False, edgecolor="#38bdf8", lw=1.6, ls="--"))
        ax_f.set_title(ttl, fontsize=8.3, pad=3)
        ax_f.axis("off")

    save_fig(fig, "fig8_register_knockout")


def main() -> None:
    ls = json.load((RESULTS_DIR / "landscape_summary.json").open())
    lt = json.load((RESULTS_DIR / "layer_trajectory.json").open())
    ms = json.load((RESULTS_DIR / "microscope_summary.json").open())
    cf = json.load((RESULTS_DIR / "counterfactual_probes.json").open())
    cr = json.load((RESULTS_DIR / "circuits_and_registers.json").open())

    fig1_offset_alignment_and_ablation(ls)
    fig2_cone_collapse_and_tokenizer(ls)
    fig3_layer_trajectory(lt)
    fig4_map_heads_and_constellation(ls, lt)
    fig5_faithfulness_benchmark(ms)
    fig6_fairlady_and_counterfactuals(cf)
    fig7_circuit_anatomy(cr)
    fig8_register_knockout(cr)
    print("[05] All 8 publication figures generated!")


if __name__ == "__main__":
    main()
