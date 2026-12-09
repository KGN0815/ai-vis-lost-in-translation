"""Independent numerical, reproducibility, and provenance validation audit for PRISM Phase II."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from common import (
    ALL_LANGS,
    DEEP_LANGS,
    FAIRLADY_ID,
    FIGURES_DIR,
    OUTPUT_DIR,
    PHASE1_NB,
    PHASE1_NB_EXPECTED_SHA256,
    RESULTS_DIR,
    ROOT,
    save_json,
)


def main() -> None:
    checks: list[dict[str, object]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        status = "PASS" if ok else "FAIL"
        print(f"[08] [{status}] {name}: {detail}")
        if not ok:
            raise AssertionError(f"Validation failed: {name} ({detail})")

    # 1. Phase I notebook bit-for-bit untouched
    p1_sha = hashlib.sha256(PHASE1_NB.read_bytes()).hexdigest()
    check("phase1_untouched", p1_sha == PHASE1_NB_EXPECTED_SHA256, f"SHA-256={p1_sha[:16]}...")

    # 2. Full landscape completeness & exact Fairlady reproduction
    ls = json.loads((RESULTS_DIR / "landscape_summary.json").read_text())
    check("full_dataset_counts", ls["num_images"] == 3600 and ls["num_languages"] == 36 and ls["total_captions"] == 261375,
          f"{ls['num_images']} imgs x {ls['num_languages']} langs = {ls['total_captions']} caps")
    check("phase1_34_of_36_match", ls["positive_match_locales"] == 34 and abs(ls["mean_match_cos_delta"] - 0.01325) < 0.0005,
          f"{ls['positive_match_locales']}/36 positive, mean={ls['mean_match_cos_delta']:+.5f}")
    fl = ls["fairlady_reproduction"]
    check("fairlady_exact_repro",
          abs(fl["en"]["mean_cosine"] - 0.1287) < 0.0002 and abs(fl["ja"]["mean_cosine"] - 0.1826) < 0.0002
          and fl["en"]["ranks"] == [1, 5] and fl["ja"]["ranks"] == [1, 1],
          f"EN={fl['en']['mean_cosine']} {fl['en']['ranks']}, JA={fl['ja']['mean_cosine']} {fl['ja']['ranks']}")

    # 3. Cross-validated offset alignment & held-out ablation sanity
    oa = ls["offset_alignment_discovery"]
    check("offset_alignment_cv", oa["cv_positive_diag_count"] >= 33 and oa["cv_dot_vs_match_pearson_r"] > 0.80,
          f"CV positive={oa['cv_positive_diag_count']}/36, CV r={oa['cv_dot_vs_match_pearson_r']}")
    cs = ls["centroid_shift_ablation"]
    check("heldout_centroid_gain", cs[3]["ja_r1"] > cs[0]["ja_r1"] + 0.04 and cs[-1]["mean_match_delta"] < cs[0]["mean_match_delta"] * 0.25,
          f"JA R@1 {cs[0]['ja_r1']:.4f} -> {cs[3]['ja_r1']:.4f}; matchΔ {cs[0]['mean_match_delta']:.5f} -> {cs[-1]['mean_match_delta']:.5f}")

    # 4. 12-layer trajectories & 48-block causal circuits + register knock-out complete
    lt = json.loads((RESULTS_DIR / "layer_trajectory.json").read_text())
    check("layer_trajectory_complete", len(lt["text_layers"]) == 13 and len(lt["vision_layers"]) == 13 and len(lt["map_heads"]) == 12,
          f"text={len(lt['text_layers'])}, vision={len(lt['vision_layers'])}, map_heads={len(lt['map_heads'])}")

    cr = json.loads((RESULTS_DIR / "circuits_and_registers.json").read_text())
    t_ab = cr["text_circuits"]["ablations"]
    v_ab = cr["vision_circuits"]["ablations"]
    t_l10 = [r for r in t_ab if r["layer"] == 10 and r["kind"] == "attn"][0]
    t_l10_dla = [d for d in cr["text_circuits"]["dla"] if d["component"] == "attn_10"][0]
    v_l12 = [r for r in v_ab if r["layer"] == 12 and r["kind"] == "mlp"][0]
    ra = cr["register_analysis"]
    check("circuits_48_blocks", len(t_ab) == 24 and len(v_ab) == 24, f"text={len(t_ab)}, vision={len(v_ab)}")
    check("text_attn_l10_convergence",
          t_l10["match_delta_drop"] > 0.0045 and abs(t_l10["match_delta_drop"] - t_l10_dla["match_delta_contrib"]) < 0.0005,
          f"Causal={t_l10['match_delta_drop']:+.5f} vs DLA={t_l10_dla['match_delta_contrib']:+.5f}, R@1_drop={t_l10['r1_drop']*100:+.2f}pt")
    check("vision_mlp_l12_fairlady", v_l12["fairlady_gap_drop"] > 0.05,
          f"Fairlady gap drop={v_l12['fairlady_gap_drop']:+.4f}, matchΔ drop={v_l12['match_delta_drop']:+.5f}")
    check("register_sink_knockout",
          ra["max_to_median_norm_ratio"] > 10.0 and ra["knockout_curve"][-1]["reg_r1"] > ra["knockout_curve"][0]["reg_r1"],
          f"Max/Med norm={ra['max_to_median_norm_ratio']}x, R@1 {ra['knockout_curve'][0]['reg_r1']*100:.2f}% -> {ra['knockout_curve'][-1]['reg_r1']*100:.2f}%")

    # 5. Microscope 48 cases x 10 languages finite, IG completeness <= 0.002 on 100% of 360 unbiased targets
    ms = json.loads((RESULTS_DIR / "microscope_summary.json").read_text())
    q = ms["quality_summary"]
    check("pixel_ig_completeness_100pct", q["pixel_ig_pass_002"] == 360 and q["pixel_ig_max_res"] <= 0.002,
          f"{q['pixel_ig_pass_002']}/360 pass, max |res|={q['pixel_ig_max_res']}")
    check("latent_ig_completeness_100pct", q["latent_ig_max_res"] <= 0.0005,
          f"max |res|={q['latent_ig_max_res']}")

    cases_dir = RESULTS_DIR / "microscope_cases"
    case_files = sorted(cases_dir.glob("case_*.json"))
    check("all_48_case_files", len(case_files) == 48, f"Found {len(case_files)} case JSONs")
    for cf in case_files:
        c = json.loads(cf.read_text())
        for l in DEEP_LANGS:
            for m in ("latent_ig", "chefer_map", "pixel_ig", "grid_lime"):
                arr = np.array(c["deep"][l]["maps"][m], dtype=np.float64)
                assert arr.shape == (16, 16) and np.all(np.isfinite(arr)), f"Invalid map in {cf.name} {l} {m}"
    check("all_1920_maps_finite_16x16", True, "Verified 48 x 10 x 4 = 1,920 16x16 maps finite")

    # 6. Counterfactuals complete
    cfp = json.loads((RESULTS_DIR / "counterfactual_probes.json").read_text())
    check("counterfactual_cases", len(cfp["cases"]) == 8, f"{len(cfp['cases'])} controlled counterfactual cases")

    # 7. Deliverables present & non-empty
    figs = sorted(FIGURES_DIR.glob("fig*.png"))
    svgs = sorted(FIGURES_DIR.glob("fig*.svg"))
    check("figures_generated", len(figs) == 8 and len(svgs) == 8, f"{len(figs)} PNG + {len(svgs)} SVG figures")
    html_p = OUTPUT_DIR / "SigLIP_Prism_Research_Note.html"
    pdf_p = ROOT.parents[1] / "final-presentation" / "Lost-in-Translation.pdf"
    nb_p = ROOT / "Phase2_SigLIP_Prism.ipynb"
    csv_p = OUTPUT_DIR / "image_attributions.csv"
    check("deliverables_present", all(p.exists() and p.stat().st_size > 1000 for p in (html_p, pdf_p, nb_p, csv_p)),
          f"HTML={html_p.stat().st_size/1e6:.2f}MB, PDF={pdf_p.stat().st_size/1e3:.0f}KB, NB={nb_p.stat().st_size/1e3:.0f}KB")

    # 8. Notebook has zero error outputs and all code cells executed
    nb = json.loads(nb_p.read_text())
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    err_cells = [i for i, c in enumerate(code_cells) if any(o.get("output_type") == "error" for o in c.get("outputs", []))]
    check("notebook_clean_execution", len(err_cells) == 0 and all(c["execution_count"] is not None for c in code_cells),
          f"{len(code_cells)} code cells executed, {len(err_cells)} errors")

    save_json(RESULTS_DIR / "validation_audit.json", {"status": "PASS", "checks": checks})
    print("[08] ALL VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
