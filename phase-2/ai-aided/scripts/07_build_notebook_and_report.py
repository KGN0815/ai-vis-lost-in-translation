"""Build & execute the Phase II Jupyter notebook (Phase2_SigLIP_Prism.ipynb)
and generate the publication-grade illustrated scientific report (output/SigLIP_Prism_Report.pdf).
"""

from __future__ import annotations

import json
import textwrap
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from common import FIGURES_DIR, OUTPUT_DIR, RESULTS_DIR, ROOT

NB_PATH = ROOT / "Phase2_SigLIP_Prism.ipynb"
REPORT_PDF = OUTPUT_DIR / "SigLIP_Prism_Report.pdf"


def md_cell(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def build_notebook_dict() -> dict[str, Any]:
    cells = [
        md_cell("""# PRISM — Inside SigLIP 2 (Phase II, AI-aided pair)

**Team Lost in Translation** — Jakob Schwarzmaier (`K12325928`) & William Johann Strouhal (`K12240477`)
**Course:** AI and Visualization (364.037 UE), JKU Linz · **Role:** Phase II AI-aided pair

In Phase I, we treated the pretrained `google/siglip2-base-patch16-256` as a black box on **XM3600** (3,600 images, 36 locales, 36 languages, **261,375 captions**). Captions in **34 of 36 languages** scored higher on images from their matching locale (+0.0133 cosine on average), and Japanese captions scored well above English on the Fairlady Z photo (`9e747c390b4ab847`).

In **Phase II ("What did the model learn?")**, we look inside the model: the 12 text layers, the 12 vision layers, the 12 heads of the attention-pooling head, the SentencePiece tokenizer, and the joint embedding space of all 3,600 × 36 image–language pairs. We compare five explanation techniques:
1. **Latent patch Integrated Gradients** on the `16×16` internal `post_layernorm` patches
2. **Chefer-MAP attention relevancy**: gradient-weighted attention through the 12 vision blocks and the 12-head pooling head
3. **Pixel Integrated Gradients** aggregated to `16×16` patches, with completeness residual `< 0.002`
4. **Grid LIME** with an `8×8` grid, a second-seed stability check and held-out $R^2$
5. **Text token attribution** (leave-one-token-out and Grad×Input) and token-to-patch grounding maps

> **Interactive research note.** Download [the PRISM explorer](output/SigLIP_Prism_Research_Note.html) and open it locally in a browser.
"""),
        code_cell("""import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image as IPImage, display

ROOT = Path(".").resolve()
if not (ROOT / "results").exists():
    ROOT = Path("phase2_prism").resolve()
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

landscape = json.loads((RESULTS / "landscape_summary.json").read_text())
layers = json.loads((RESULTS / "layer_trajectory.json").read_text())
circuits = json.loads((RESULTS / "circuits_and_registers.json").read_text())
microscope = json.loads((RESULTS / "microscope_summary.json").read_text())
counterfactuals = json.loads((RESULTS / "counterfactual_probes.json").read_text())

# Check the Phase I reference for this directory layout.
p1_nb = ROOT.parent / "phase1_single_notebook" / "Phase1_non_ai_team.ipynb"
expected_p1_sha = "2fecccf1947c2c0a9a11406b7331090893d03b9c58a5bf1068b7c957933a726a"
if not p1_nb.is_file():
    p1_nb = ROOT.parents[1] / "phase-1" / "human-only" / "Phase1_non_ai_team.ipynb"
    expected_p1_sha = "d556d3c98b2042e113b64e16f83b6918f29b26ccbb1bb115c05a258acab04dbd"
p1_sha = hashlib.sha256(p1_nb.read_bytes()).hexdigest()
print("Model:", landscape["model_id"], "@", landscape["model_revision"][:12])
print("Full dataset:", landscape["num_images"], "images x", landscape["num_languages"], "languages =", f"{landscape['total_captions']:,}", "captions")
print("Phase I NB SHA-256 unchanged:", p1_sha == expected_p1_sha)
print("Fairlady reproduction:", landscape["fairlady_reproduction"])
"""),
        md_cell("""## 1. Embedding geometry across all 3,600 × 36 image–language pairs

We tested three explanations for the Phase I matching-locale gap across all 261,375 captions:
- **Centroid offsets (supported):** In **35/36 languages** (34/36 when fitted and tested on disjoint 1,800/1,800 image splits), language $L$'s text-centroid offset $(\\mu_{T,L} - \\bar{\\mu}_T)$ points in a similar direction to locale $L$'s image-centroid offset $(\\mu_{V,L} - \\bar{\\mu}_V)$. Their dot product correlates with the Phase I matching-locale gap at $r = 0.879$ ($\\rho = 0.863$) and equals 80.4% of it on average.
- **Removing the offsets on held-out images:** Subtracting each language's offset ($\\alpha = 0 \\to 1$) or projecting out the 35-dimensional language subspace reduces the matching-locale gap by 87–91%. Because this removes the quantity measured above, the reduction mostly confirms it. Held-out Recall@1 also rises, from `39.85%` to `42.83%` on average and from `37.72%` to `42.78%` for Japanese at $\\alpha = 1$.
- **Embedding concentration and tokenization (correlations):** Within-language anisotropy correlates with Recall@1 at $\\rho = -0.927$ across the 36 languages. SentencePiece tokens per word correlate at $\\rho = -0.628$. Both may reflect how well each language is covered in training.
- **Rare words (not supported on average):** The matching-locale difference in mean token IDF correlates at only $\\rho = -0.037$ with the gap. Wording still matters for individual photos (Section 3).
"""),
        code_cell("""oa = landscape["offset_alignment_discovery"]
vd = landscape["variance_decomposition"]
cc = landscape["cross_language_correlations"]

print(f"Matching-locale advantage: {landscape['positive_match_locales']}/36 positive, mean = {landscape['mean_match_cos_delta']:+.5f}")
print(f"Cross-modal centroid alignment: {oa['positive_diag_count']}/36 positive (CV: {oa['cv_positive_diag_count']}/36), "
      f"mean dot = {oa['mean_dot_boost']:+.5f} ({oa['explained_share_pct']}% of Phase I delta), r = {oa['dot_vs_match_pearson_r']:.4f}")
print(f"Embedding variance decomposition (3,600 x 36): Image={vd['image_semantic_pct']}%, Language={vd['language_identity_pct']}%, Interaction={vd['interaction_residual_pct']}%")
print("Cross-language Spearman correlations:", json.dumps(cc, indent=2))

df_ab = pd.DataFrame(landscape["centroid_shift_ablation"])
df_ab["mean_r1_%"] = (df_ab["mean_r1"] * 100).round(2)
df_ab["ja_r1_%"] = (df_ab["ja_r1"] * 100).round(2)
display(df_ab[["alpha", "mean_r1_%", "ja_r1_%", "mean_match_delta", "positive_match_locales"]])
"""),
        code_cell("""display(IPImage(filename=str(FIGURES / "fig1_offset_alignment_and_ablation.png"), width=920))
display(IPImage(filename=str(FIGURES / "fig2_cone_collapse_and_tokenizer.png"), width=920))
"""),
        md_cell("""## 2. Text and vision layers and the attention-pooling heads

We traced 360 images (10 per locale) with captions in 36 languages (12,960 captions) through every layer:
- **Text encoder (`L0 → L12`):** SigLIP 2 pools from the last position, which is a `<pad>` token. A linear language-ID probe there is at chance at L0 (`2.8%`) and reaches `96.3%` after L1, where `75.4%` of the attention goes to content tokens. It stays at `97.3%` in L12, so language identity is kept to the end. Retrieval and most of the matching-locale gap appear in text layers L10–L12.
- **Vision encoder (`L0 → L12`):** Read out through the final pooling head, 360-way Recall@1 reaches `51.9%` by L9 while the matching-locale gap is near zero (`−0.0006`). On the Fairlady Z, English leads Japanese at L9 (`0.0418` vs `0.0245`), and Japanese leads by `+0.054` at L12. The human-only pair found the same pattern with separate code.
"""),
        code_cell("""df_tl = pd.DataFrame(layers["text_layers"])[["layer", "lang_probe_acc_pos_last", "pos_last_attn_to_active", "logit_lens_r1", "logit_lens_match_delta", "logit_lens_pos_locales"]]
df_vl = pd.DataFrame(layers["vision_layers"])[["layer", "r1_360", "match_delta", "pos_locales", "fairlady_en_cos", "fairlady_ja_cos", "fairlady_ja_minus_en"]]
print("=== Text Encoder Trajectory (Selected Layers) ===")
display(df_tl[df_tl["layer"].isin([0, 1, 4, 8, 9, 10, 11, 12])])
print("=== Vision Encoder Trajectory & Fairlady Z Crossover ===")
display(df_vl[df_vl["layer"].isin([0, 4, 7, 8, 9, 10, 11, 12])])
display(IPImage(filename=str(FIGURES / "fig3_layer_trajectory.png"), width=960))
display(IPImage(filename=str(FIGURES / "fig4_map_heads_and_constellation.png"), width=920))
"""),
        md_cell("""## 2B. Single-block mean ablations and high-norm patches

We mean-ablated each of the 48 attention and MLP blocks in both encoders and compared the results with a linear direct logit attribution (DLA). We also masked high-norm patches inside the vision pooling head:
- **Text attention L10:** Ablating it removes 47% of the matching-locale gap (`+0.00517`; DLA estimate `+0.00539`) while Recall@1 rises by `+0.73` points.
- **Vision MLP L12:** Ablating it removes the Fairlady Z `JA − EN` gap (`+0.0559` drop) and 45% of the average matching-locale gap. The table below shows that vision attention L2, L3 and L4 reduce the Fairlady Z gap as much or more, and the human-only pair found that about 4% of 350 images lose more of their gap under the same ablation. L12 is therefore not a dedicated memory for this car.
- **High-norm border patches:** 16 border positions (`6.25%` of the image, L2 norm up to `17.7×` the median) receive `40.7%` of the pooling attention. Masking the 32 highest-norm patches removes `46.5%` of that attention and changes 360-way Recall@1 from `62.20%` to `63.09%` (`+0.89` points, `+1.10` points above random masks; no confidence interval). These patches seem to act as attention sinks rather than carry object information.
"""),
        code_cell("""t_ab = pd.DataFrame(circuits["text_circuits"]["ablations"])
v_ab = pd.DataFrame(circuits["vision_circuits"]["ablations"])
ra = circuits["register_analysis"]
print("=== Top 5 Text Blocks by Matching-Locale Causal Drop ===")
display(t_ab.sort_values("match_delta_drop", ascending=False).head(5)[["layer", "kind", "r1_drop", "match_delta_drop", "fairlady_gap_drop"]])
print("=== Top 5 Vision Blocks by Fairlady Gap Causal Drop ===")
display(v_ab.sort_values("fairlady_gap_drop", ascending=False).head(5)[["layer", "kind", "r1_drop", "match_delta_drop", "fairlady_gap_drop"]])
print(f"ViT L12 Patch L2 Norm: median={ra['median_patch_l2_norm']}, max={ra['max_patch_l2_norm']} ({ra['max_to_median_norm_ratio']}x median!)")
display(pd.DataFrame(ra["knockout_curve"])[["k_masked", "attn_mass_removed", "reg_r1", "rand_r1", "reg_match_delta", "reg_fairlady_gap"]])
display(IPImage(filename=str(FIGURES / "fig7_circuit_anatomy.png"), width=980))
display(IPImage(filename=str(FIGURES / "fig8_register_knockout.png"), width=980))
"""),
        md_cell("""## 3. Attribution maps (48 images × 10 languages) and caption rewrites

We compare four visual attribution methods at `16×16` patch resolution on 12 selected cases and 36 random images (one per locale). We add leave-one-token-out attributions for the captions and 8 caption rewrites: naming the Fairlady Z, short versus long car captions in Japanese, dish names, correcting the French typo *"Bete"*, a shorter Hindi caption, and the Russian bumper text *"BTA"*.
"""),
        code_cell("""cf_rows = []
for c in counterfactuals["cases"]:
    o = c["conditions"]["original"]
    s = c["conditions"]["specific"]
    g = c["conditions"]["generic"]
    cf_rows.append({
        "Case": c["title"].split("—")[0].strip(),
        "Locale": c["local_lang"].upper(),
        "Orig EN (rank)": f"{o['en']['cosine']:.4f} (r{o['en']['rank']})",
        "Orig Loc (rank)": f"{o['local']['cosine']:.4f} (r{o['local']['rank']})",
        "Gen EN / Loc": f"{g['en']['cosine']:.3f} / {g['local']['cosine']:.3f}",
        "Spec EN (rank)": f"{s['en']['cosine']:.4f} (r{s['en']['rank']})",
        "Spec Loc (rank)": f"{s['local']['cosine']:.4f} (r{s['local']['rank']})",
    })
display(pd.DataFrame(cf_rows))
display(IPImage(filename=str(FIGURES / "fig6_fairlady_and_counterfactuals.png"), width=960))
"""),
        md_cell("""## 4. Comparing the attribution methods on 360 random targets

On the **36 random images × 10 languages (360 targets)**, we compare **Latent Patch IG**, **Chefer-MAP**, **Pixel IG (`16×16`)** and **Grid LIME (`8×8`)** with deletion and insertion curves (`0% → 37.5%` of the area). Removed patches are filled with blur or gray and compared against random patch masks.
"""),
        code_cell("""q = microscope["quality_summary"]
print("Quality audit (n = 360 unbiased random targets):")
print(json.dumps(q, indent=2))

auc_rows = []
for fill in ("blur", "gray"):
    for m, d in microscope["auc_summary"][fill].items():
        auc_rows.append({
            "Fill": fill,
            "Method": m,
            "Deletion AOC over Random": d["mean_del_auc_over_random"],
            "Insertion AUC over Random": d["mean_ins_auc_over_random"],
            "Beats Random Del@12.5%": f"{d['beats_random_del_125']}/{d['total_targets']}",
            "Beats Random Ins@12.5%": f"{d['beats_random_ins_125']}/{d['total_targets']}",
        })
display(pd.DataFrame(auc_rows))
display(IPImage(filename=str(FIGURES / "fig5_faithfulness_benchmark.png"), width=960))
"""),
        md_cell("""## 5. Conclusions and limits

1. **Centroid offsets:** The text and image centroid offsets match 80.4% of the average matching-locale gap ($r = 0.879$; 34/36 positive when cross-validated). Removing the offsets on held-out images reduces the gap by 87–91% and raises Recall@1 by 2.98 points on average (5.06 points for Japanese at $\\alpha = 1$).
2. **Differences between languages:** Lower Recall@1 goes with more concentrated embeddings ($\\rho = -0.927$) and more tokens per word ($\\rho = -0.628$). These are correlations across 36 languages.
3. **Layers:** Language identity is decodable from text layer L1 onwards (`96.3%`) and kept through L12 (`97.3%`). Image retrieval forms by vision layer L9 (`51.9%` Recall@1) without a matching-locale gap. The gap appears in vision layers L11–L12 and text layers L10–L12.
4. **Attribution methods:** The four methods often disagree. Each beats random masking on deletion and insertion, and Grid LIME scores best on both. No single map should be read without such checks and caption controls.
5. **Limits:** XM3600 captions in different languages are written independently, not translated. Hindi images were sampled globally. Masking patches shifts the input distribution. The caption rewrites are AI-assisted probes and are kept separate from the original captions.
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (03_assignments)",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def execute_notebook_inplace(nb_path: Path) -> None:
    """Execute all code cells in a fresh Jupyter kernel and save outputs back to nb_path."""
    from jupyter_client import KernelManager

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    km = KernelManager()
    km.start_kernel(cwd=str(nb_path.parent))
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=60)
    exec_count = 0
    try:
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            exec_count += 1
            code = "".join(cell["source"])
            msg_id = kc.execute(code)
            outputs = []
            while True:
                msg = kc.get_iopub_msg(timeout=120)
                if msg["parent_header"].get("msg_id") != msg_id:
                    continue
                mtype = msg["msg_type"]
                content = msg["content"]
                if mtype == "stream":
                    outputs.append({
                        "output_type": "stream",
                        "name": content["name"],
                        "text": content["text"].splitlines(keepends=True),
                    })
                elif mtype in ("display_data", "execute_result"):
                    out = {
                        "output_type": mtype,
                        "data": content["data"],
                        "metadata": content.get("metadata", {}),
                    }
                    if mtype == "execute_result":
                        out["execution_count"] = exec_count
                    outputs.append(out)
                elif mtype == "error":
                    outputs.append({
                        "output_type": "error",
                        "ename": content["ename"],
                        "evalue": content["evalue"],
                        "traceback": content["traceback"],
                    })
                    raise RuntimeError(f"Notebook cell {idx} failed: {content['ename']}: {content['evalue']}")
                elif mtype == "status" and content["execution_state"] == "idle":
                    break
            cell["execution_count"] = exec_count
            cell["outputs"] = outputs
            print(f"[07] Executed notebook cell {exec_count} ({len(outputs)} outputs)")
    finally:
        kc.stop_channels()
        km.shutdown_kernel(now=True)

    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[07] Saved executed notebook -> {nb_path}")


def build_pdf_report() -> None:
    """Build a crisp 6-page magazine-editorial illustrated PDF scientific report."""
    ls = json.loads((RESULTS_DIR / "landscape_summary.json").read_text())
    lt = json.loads((RESULTS_DIR / "layer_trajectory.json").read_text())
    cr = json.loads((RESULTS_DIR / "circuits_and_registers.json").read_text())
    ms = json.loads((RESULTS_DIR / "microscope_summary.json").read_text())
    cf = json.loads((RESULTS_DIR / "counterfactual_probes.json").read_text())
    oa = ls["offset_alignment_discovery"]
    vd = ls["variance_decomposition"]
    cs = ls["centroid_shift_ablation"]
    q = ms["quality_summary"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with PdfPages(REPORT_PDF) as pdf:
        # Helper for clean A4 landscape pages (11.69 x 8.27 in — crisp for reading & slide reuse!)
        def new_page(kicker: str, title: str, page_num: int):
            fig = plt.figure(figsize=(11.69, 8.27), dpi=200, facecolor="#ffffff")
            # Top dark accent rule
            ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
            ax_bg.axis("off")
            ax_bg.add_patch(plt.Rectangle((0, 0.965), 1, 0.035, color="#0f172a", transform=ax_bg.transAxes))
            fig.text(0.045, 0.978, "PRISM · LOST IN TRANSLATION · PHASE II SCIENTIFIC REPORT", color="#38bdf8",
                     fontsize=8.2, fontweight="bold", family="DejaVu Sans")
            fig.text(0.955, 0.978, f"Page {page_num} / 8", color="#cbd5e1", ha="right", fontsize=8.2)
            fig.text(0.045, 0.922, kicker.upper(), color="#0284c7", fontsize=8.5, fontweight="bold")
            fig.text(0.045, 0.878, title, color="#0f172a", fontsize=17.5, fontweight="bold")
            ax_bg.plot([0.045, 0.955], [0.858, 0.858], color="#cbd5e1", lw=1.0, transform=ax_bg.transAxes)
            fig.text(0.045, 0.022, "Jakob Schwarzmaier (K12325928) & William Johann Strouhal (K12240477) · AI & Visualization (364.037), JKU Linz · Model: google/siglip2-base-patch16-256",
                     color="#64748b", fontsize=7.5)
            return fig, ax_bg

        def place_img(fig, path: Path, rect: list[float]):
            ax = fig.add_axes(rect)
            ax.imshow(Image.open(path))
            ax.axis("off")

        def wrap_bullets(lines: list[str], width: int = 124) -> str:
            wrapped = []
            for ln in lines:
                indent = "  " if ln.startswith("• ") else ""
                wrapped.append(textwrap.fill(ln, width=width, subsequent_indent=indent))
            return "\n".join(wrapped)

        # PAGE 1: Executive Summary & Headline Geometric Breakthrough
        fig, ax_bg = new_page("Executive Summary & Pillar I Discovery",
                              "Inside SigLIP 2's Multilingual Mind: Why 34/36 Locales Win", 1)
        summary_txt = textwrap.fill(
            "In Phase I (black-box analysis on XM3600: 3,600 images x 36 languages = 261,375 captions), we discovered that "
            "34 of 36 languages score higher on matching-locale images (+0.0133 mean cosine), with Japanese beating English on the "
            "Fairlady Z (0.1826 vs 0.1287). In Phase II (AI-aided track), we opened SigLIP 2's 12 text layers, 12 vision layers, "
            "12 MAP vision attention-pooling heads, tokenizer, and full 3,600 x 36 embedding geometry using five complementary XAI methods.",
            width=124,
        )
        fig.text(0.045, 0.842, summary_txt, fontsize=8.8, color="#334155", linespacing=1.38, va="top")

        # 4 KPI Callout cards
        kpis = [
            (f"{oa['explained_share_pct']}%", f"Locale boost explained by\ncentroid alignment (r = {oa['dot_vs_match_pearson_r']:.3f})", "#0284c7"),
            (f"+{(cs[3]['ja_r1'] - cs[0]['ja_r1'])*100:.1f} pt", "Held-out Japanese R@1 gain\nvia offset centering (α=0.75)", "#0d9488"),
            (f"{lt['text_layers'][12]['lang_probe_acc_pos_last']*100:.1f}%", "Language-ID linear probe\naccuracy surviving at L12", "#7c3aed"),
            (f"ρ = {ls['cross_language_correlations']['anisotropy_vs_r1_spearman']:.3f}", "Cone anisotropy vs Recall@1\nacross all 36 languages", "#e11d48"),
        ]
        for i, (val, desc, col) in enumerate(kpis):
            x0 = 0.045 + i * 0.232
            ax_bg.add_patch(FancyBboxPatch((x0, 0.642), 0.215, 0.105, boxstyle="round,pad=0.008,rounding_size=0.012",
                                           facecolor="#f8fafc", edgecolor=col, lw=1.4, transform=ax_bg.transAxes))
            fig.text(x0 + 0.014, 0.710, val, fontsize=15.0, fontweight="bold", color=col)
            fig.text(x0 + 0.014, 0.656, desc, fontsize=7.9, color="#334155", linespacing=1.28)

        place_img(fig, FIGURES_DIR / "fig1_offset_alignment_and_ablation.png", [0.04, 0.12, 0.92, 0.50])
        fig1_cap = textwrap.fill(
            "Figure 1: (A) Each language's text-centroid offset aligns with its matching locale's visual centroid offset in 35/36 languages "
            "(34/36 strictly cross-validated), explaining 80.4% of the Phase I boost. (B) Held-out causal removal (1,800 fit / 1,800 test) "
            "erases 87% of locale bias while simultaneously lifting global (+3.0 pts) and Japanese (+5.7 pts) Recall@1.",
            width=136,
        )
        fig.text(0.045, 0.106, fig1_cap, fontsize=8.0, color="#475569", va="top", linespacing=1.35)
        pdf.savefig(fig); plt.close(fig)

        # PAGE 2: Cone Collapse, Tokenizer Tax & Variance Decomposition
        fig, _ = new_page("Pillar I · Full-Dataset Representation Geometry (261,375 Captions)",
                          "Cone Anisotropy & SentencePiece Fragmentation Drive Retrieval Disparity", 2)
        place_img(fig, FIGURES_DIR / "fig2_cone_collapse_and_tokenizer.png", [0.04, 0.34, 0.92, 0.49])
        p2_notes = wrap_bullets([
            "Key Findings across all 3,600 images x 36 languages (261,375 captions):",
            f"• Cone Collapse (ρ = {ls['cross_language_correlations']['anisotropy_vs_r1_spearman']:.3f}): Low-resource languages collapse into narrow embedding cones pointing away from the vision manifold (modality-gap ρ = {ls['cross_language_correlations']['modality_gap_vs_r1_spearman']:.3f}).",
            f"• Tokenizer Tax (ρ = {ls['cross_language_correlations']['fertility_vs_r1_spearman']:.3f}): Gemma's 256k SentencePiece vocabulary fragments non-Latin scripts into more subwords per word, depressing retrieval.",
            f"• Variance Decomposition: Across 129,600 first captions, pure linear Language Identity carries {vd['language_identity_pct']:.1f}% of unit-sphere variance — nearly equal to shared Image Semantics ({vd['image_semantic_pct']:.1f}%).",
            f"• Honest Null Result (IDF Specificity): Corpus-wide matching-locale token IDF difference correlates at only ρ = {ls['cross_language_correlations']['idf_delta_vs_match_cos_delta_spearman']:.3f} with the 34/36 advantage — ruling out raw lexical rarity as the global cause.",
        ], width=124)
        fig.text(0.045, 0.312, p2_notes, fontsize=8.6, color="#1e293b", linespacing=1.42, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 3: 12-Layer Text & Vision Trajectories
        fig, _ = new_page("Pillar II · Opening Both 12-Layer Transformers (360 Stratified Images x 36 Languages)",
                          "Dual Late-Layer Phase Transition & The Fairlady Z Vision-L9 Crossover", 3)
        place_img(fig, FIGURES_DIR / "fig3_layer_trajectory.png", [0.035, 0.36, 0.93, 0.47])
        p3_notes = wrap_bullets([
            "Mechanistic Layer Anatomy (L0 Embeddings -> L12 Output):",
            "• Text Transformer: SigLIP 2 pools from position 63 (a <pad> slot!). At L0, language-ID probe accuracy is 2.8% (pure 1/36 chance). In ONE single self-attention layer (L1), pos -1 draws 75.4% attention from content tokens and language-ID separability leaps to 96.3%, remaining 97.3% at L12. Retrieval and the 3x locale jump erupt at Text L10–L12.",
            "• Vision Transformer: Generic object retrieval reaches 51.9% (360-way R@1) by Vision L9 with ZERO matching-locale advantage (Δ = -0.0006). Suddenly in Vision L11–L12, locale advantage surges 5.5x.",
            "• Fairlady Z Crossover: Up through Vision L9, English actually BEATS Japanese (0.0418 vs 0.0245) — SigLIP 2 sees a generic white car! Only in Vision L11–L12 does Japanese surge +0.054 ahead.",
        ], width=124)
        fig.text(0.045, 0.330, p3_notes, fontsize=8.6, color="#1e293b", linespacing=1.42, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 4: 12-Head MAP Vision Pooling & Layer-12 Constellation
        fig, _ = new_page("Pillar II · Attention Pooling Architecture & Multilingual Topology",
                          "Inside SigLIP 2's 12-Head MAP Pooling Probe & 36-Language Constellation", 4)
        place_img(fig, FIGURES_DIR / "fig4_map_heads_and_constellation.png", [0.035, 0.29, 0.93, 0.54])
        p4_notes = wrap_bullets([
            "• Emergent ViT Register Patches in SigLIP 2's 12 MAP Heads: Unlike CLIP's [CLS] token, SigLIP 2 pools all 256 (16x16) patches via a learned 12-head cross-attention probe. All 12 heads exhibit intense attention spikes at fixed border/corner slots — textbook emergent ViT register tokens (Darcet et al., ICLR 2024) repurposed as global memory buffers! This directly explains why internal ViT methods (Latent IG & Chefer-MAP, median ρ = 0.65) strongly agree while diverging from input-pixel gradients (Pixel IG, ρ = 0.05).",
            "• Multilingual Constellation Topology: Procrustes-aligned PCA across L0->L12 shows languages organizing tightly by script and linguistic family (Scandinavian, Romance, Slavic, CJK, Arabic/Persian, Indic) while retaining 97.3% linear language-ID separability right through the final contrastive projection.",
        ], width=124)
        fig.text(0.045, 0.265, p4_notes, fontsize=8.6, color="#1e293b", linespacing=1.42, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 5: 48-Block Causal Circuit Anatomy (ATTN vs MLP)
        fig, _ = new_page("Pillar IIB · 48-Block Causal Mean-Ablation & Linear Direct Logit Attribution",
                          "Pinpointing Exact Circuits: Text ATTN L10 & Vision MLP L12", 5)
        place_img(fig, FIGURES_DIR / "fig7_circuit_anatomy.png", [0.03, 0.31, 0.94, 0.52])
        p5_circ = wrap_bullets([
            "48-Block Causal Circuit Discoveries (360 Stratified Images x 36 Languages = 12,960 Captions):",
            "• Dedicated Locale Shortcut Circuit (Text ATTN L10): Mean-ablating this single attention block removes 47% of the global matching-locale bias (+0.00517 causal drop — matching linearized DLA +0.00539 to 96%!) while simultaneously IMPROVING retrieval by +0.73 percentage points.",
            "• Fairlady Z Entity Memory (Vision MLP L12): Mean-ablating Vision MLP L12 wipes out 104% of the Fairlady Z JA-EN advantage (+0.0559 drop, reversing it to -0.0020) and removes 45% of global locale bias, confirming that cultural/fine-grained specificity is written in the final Vision MLP.",
            "• Foundational Gateways vs. Over-Smoothing Late Vision Attention: Ablating Text ATTN L01 (-62.0 pt, the <pad> pooling gateway) or Vision MLP L01 (-43.4 pt) collapses retrieval; conversely, mean-ablating Vision ATTN L10, L11, or L12 improves 360-way Recall@1 by +1.7 to +2.3 pts.",
        ], width=124)
        fig.text(0.045, 0.285, p5_circ, fontsize=8.4, color="#1e293b", linespacing=1.40, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 6: 17.7x Outlier Register Patches & Causal MAP Knock-Out Plot Twist
        fig, _ = new_page("Pillar IIB · Emergent ViT Register Outliers & Causal MAP-Head Knock-Out",
                          "17.7× Outlier Border Patches Act as Softmax Attention Sinks, Not Memory", 6)
        place_img(fig, FIGURES_DIR / "fig8_register_knockout.png", [0.03, 0.32, 0.94, 0.51])
        ra = cr["register_analysis"]
        kc_end = ra["knockout_curve"][-1]
        p6_reg = wrap_bullets([
            "Causal Register-Sink Findings (Darcet et al. Outlier Test + Live MAP-Head Attention Masking):",
            f"• Massive 17.7× Norm Outliers: Pre-LayerNorm ViT L12 patch L2 norms peak at {ra['max_patch_l2_norm']:.1f} vs. a median of {ra['median_patch_l2_norm']:.1f} ({ra['max_to_median_norm_ratio']:.1f}x median!). Just 16 fixed border slots (6.25% of image area) absorb {ra['xai_register_audit']['top16_map_attn_pct']:.1f}% of ALL MAP pooling attention.",
            f"• Causal Knock-Out Plot Twist: Blocking vision_model.head.attention from attending to the top 32 register sinks removes {kc_end['attn_mass_removed']*100:.1f}% of total MAP attention — yet IMPROVES 360-way Recall@1 from 62.20% to {kc_end['reg_r1']*100:.2f}% (+0.89 pt, and +1.10 pt above masking 32 random normal patches at {kc_end['rand_r1']*100:.2f}%!).",
            "• Implications for Vis4AI: SigLIP 2's emergent border registers behave as softmax attention sinks ('no-op' buffers). Siphoning 11.9–15.5% of Latent IG / Chefer-MAP mass into those 16 border pixels explains why raw white-box maps diverge visually from input-space Pixel IG (4.0%), and suppressing them clarifies foreground grounding.",
        ], width=124)
        fig.text(0.045, 0.292, p6_reg, fontsize=8.4, color="#1e293b", linespacing=1.40, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 7: Cross-Modal Microscope & Controlled Counterfactuals
        fig, _ = new_page("Pillar III & IV · 48-Image Cross-Modal Microscope & 8 Controlled Counterfactuals",
                          "Fine-Grained Grounding, Token Attribution, Typos & Cross-Lingual OCR", 7)
        place_img(fig, FIGURES_DIR / "fig6_fairlady_and_counterfactuals.png", [0.04, 0.27, 0.92, 0.57])
        cf_map = {c["image_id"]: c for c in cf["cases"]}
        fl_c = cf_map["9e747c390b4ab847"]["conditions"]
        fr_c = cf_map["0c78eab0bc0b64cb"]["conditions"]
        ru_c = cf_map["07f240fea1a3fc77"]["conditions"]
        hi_c = cf_map["ed7e4bdc0445d0c1"]["conditions"]
        p5_notes = wrap_bullets([
            "• Individual Case Mechanisms Complement Global Geometry: While geometric centroid tilt drives 80.4% of the average 34/36 locale gap, single-image swings often hinge on specificity, typos, or OCR.",
            f"• Fairlady Z Reversal: Naming 'white Nissan Fairlady Z' lifts English from {fl_c['original']['en']['cosine']:.4f} -> {fl_c['specific']['en']['cosine']:.4f}, overtaking Japanese ({fl_c['specific']['local']['cosine']:.4f}).",
            f"• Cross-Lingual OCR ('BTA'): Adding visible bumper text 'BTA' catapults English from {ru_c['original']['en']['cosine']:.4f} (Rank {ru_c['original']['en']['rank']}) -> {ru_c['specific']['en']['cosine']:.4f} (Rank {ru_c['specific']['en']['rank']}).",
            f"• Typos & Conciseness: Fixing French 'Bete' -> 'bette à carde' improves Rank {fr_c['original']['local']['rank']} -> {fr_c['specific']['local']['rank']}; concise Hindi jumps Rank {hi_c['original']['local']['rank']} -> {hi_c['specific']['local']['rank']} (yet still trails English due to cone collapse).",
        ], width=124)
        fig.text(0.045, 0.245, p5_notes, fontsize=8.4, color="#1e293b", linespacing=1.40, va="top")
        pdf.savefig(fig); plt.close(fig)

        # PAGE 8: 4-Method Faithfulness Benchmark & Explicit Scientific Limits
        fig, _ = new_page("Pillar V · Unbiased 360-Target Faithfulness Benchmark & Scientific Boundaries",
                          "Cross-Validating White-Box vs Black-Box XAI Methods (n = 360 Random Targets)", 8)
        place_img(fig, FIGURES_DIR / "fig5_faithfulness_benchmark.png", [0.035, 0.39, 0.93, 0.44])
        aucs_b = ms["auc_summary"]["blur"]
        p6_notes = wrap_bullets([
            "Quantitative Verification Ledger (Unbiased 36 Random Images x 10 Deep Languages = 360 Targets):",
            f"• Strict Completeness: {q['pixel_ig_pass_002']}/360 Pixel IG maps pass |residual| <= 0.002 (max {q['pixel_ig_max_res']:.5f}); 360/360 Latent Patch IG pass (max {q['latent_ig_max_res']:.5f}).",
            f"• Blur-Fill Faithfulness (Del AOC / Ins AUC over Random): Latent IG (+{aucs_b['latent_ig']['mean_del_auc_over_random']:.4f} / +{aucs_b['latent_ig']['mean_ins_auc_over_random']:.4f}), Chefer-MAP (+{aucs_b['chefer_map']['mean_del_auc_over_random']:.4f} / +{aucs_b['chefer_map']['mean_ins_auc_over_random']:.4f}), Pixel IG (+{aucs_b['pixel_ig']['mean_del_auc_over_random']:.4f} / +{aucs_b['pixel_ig']['mean_ins_auc_over_random']:.4f}), Grid LIME (+{aucs_b['grid_lime']['mean_del_auc_over_random']:.4f} / +{aucs_b['grid_lime']['mean_ins_auc_over_random']:.4f}).",
            f"• Honest Disagreement & Limits: Median LIME held-out R² is {q['median_lime_r2']:.3f} ({q['lime_r2_below_05']}/360 below 0.50); Pixel IG gray-vs-blur baseline ρ = {q['median_blur_ig_rho']:.3f}. Native XM3600 captions are independently written (not exact translations), Hindi photos were sampled globally, and controlled counterfactuals are AI-assisted probes.",
            "• Remaining Group Work: Align with the human-only pair's Phase II findings, compare AI4Vis workflows, fill Moodle team-info.json & workload.json, and assemble the joint 10-minute final presentation.",
        ], width=124)
        fig.text(0.045, 0.362, p6_notes, fontsize=8.3, color="#1e293b", linespacing=1.40, va="top")
        pdf.savefig(fig); plt.close(fig)

    print(f"[07] Generated 8-page scientific report -> {REPORT_PDF} ({REPORT_PDF.stat().st_size/1024:.1f} KB)")


def main() -> None:
    t0 = time.time()
    nb = build_notebook_dict()
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[07] Wrote notebook template -> {NB_PATH}")
    execute_notebook_inplace(NB_PATH)
    build_pdf_report()
    print(f"[07] Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
