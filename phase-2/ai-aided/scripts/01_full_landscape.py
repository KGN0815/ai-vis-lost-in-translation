"""Pillar 1: Full 3,600 x 36 (261,375 captions) landscape, tokenizer/IDF diagnostics,
modality-gap geometry, variance decomposition, and held-out language-subspace ablation.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from common import (
    ALL_LANGS,
    DEEP_LANGS,
    FAIRLADY_ID,
    LANG_META,
    MODEL_ID,
    MODEL_REV,
    RESULTS_DIR,
    SEED,
    linear_cka,
    load_attributions,
    load_model_and_processor,
    load_rgb_image,
    load_xm3600,
    pca_project,
    pearsonr_np,
    save_json,
    spearmanr_np,
)


@torch.no_grad()
def encode_all_images(model, processor, rows: list[dict[str, Any]], device: str) -> np.ndarray:
    cache_path = RESULTS_DIR / "gallery_image_features.npy"
    if cache_path.exists():
        feats = np.load(cache_path)
        if feats.shape == (len(rows), 768):
            print(f"[01] Loaded cached image features {feats.shape}")
            return feats

    t0 = time.time()
    n = len(rows)
    batch_size = 64
    out = np.zeros((n, 768), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        imgs = [load_rgb_image(rows[i]["image/key"]) for i in range(start, end)]
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        feats = model.vision_model(**inputs).pooler_output
        feats = feats / feats.norm(dim=-1, keepdim=True)
        out[start:end] = feats.cpu().numpy().astype(np.float32)
        if (start // batch_size) % 15 == 0 or end == n:
            print(f"[01] Encoded images {end}/{n} ({time.time() - t0:.1f}s)", flush=True)
    np.save(cache_path, out)
    return out


def main() -> None:
    t_start = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[01] Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")

    rows = load_xm3600()
    n_img = len(rows)
    n_lang = len(ALL_LANGS)
    locales = np.array([r["image/locale"] for r in rows])
    image_ids = [r["image/key"] for r in rows]
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    model, processor = load_model_and_processor(device=device, eager=False)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    # 1. Encode all 3,600 images
    img_feats = encode_all_images(model, processor, rows, device)
    img_feats_gpu = torch.from_numpy(img_feats).to(device)  # [3600, 768] float32

    # 2. Encode ALL 261,375 captions, compute exact ranks, token/IDF stats, and mean/first text embeddings
    print("[01] Encoding all 261,375 captions across 36 languages...")
    per_img_cos = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_r1 = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_r5 = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_r10 = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_rank = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_tok_len = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_mean_idf = np.zeros((n_lang, n_img), dtype=np.float32)
    per_img_max_idf = np.zeros((n_lang, n_img), dtype=np.float32)

    # First-caption ranks & cosines for clean 1-to-1 comparison too
    first_cos = np.zeros((n_lang, n_img), dtype=np.float32)
    first_rank = np.zeros((n_lang, n_img), dtype=np.int32)

    # Mean normalized text embedding per (lang, img) for full 3600x36 geometry
    text_mean_feats = np.zeros((n_lang, n_img, 768), dtype=np.float16)
    text_first_feats = np.zeros((n_lang, n_img, 768), dtype=np.float16)

    lang_token_stats: dict[str, dict[str, Any]] = {}
    fairlady_idx = image_ids.index(FAIRLADY_ID)
    fairlady_check: dict[str, Any] = {}

    t_enc = time.time()
    for li, lang in enumerate(ALL_LANGS):
        captions_flat: list[str] = []
        img_indices: list[int] = []
        is_first: list[bool] = []
        for idx, r in enumerate(rows):
            caps = r[lang]["caption"]
            for ci, c in enumerate(caps):
                captions_flat.append(c.lower())
                img_indices.append(idx)
                is_first.append(ci == 0)

        m = len(captions_flat)
        img_indices_np = np.array(img_indices, dtype=np.int32)
        is_first_np = np.array(is_first, dtype=bool)

        # Tokenize all captions for this language once
        tok_out = tok(
            captions_flat,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        input_ids_all = tok_out["input_ids"]  # [M, 64]

        # Compute exact document frequency across the 3,600 images for IDF specificity
        ids_np = input_ids_all.numpy()
        doc_freq: Counter[int] = Counter()
        img_token_sets: list[set[int]] = [set() for _ in range(n_img)]
        cap_tok_lens = np.zeros(m, dtype=np.float32)
        cap_char_lens = np.array([len(c) for c in captions_flat], dtype=np.float32)
        cap_byte_lens = np.array([len(c.encode("utf-8")) for c in captions_flat], dtype=np.float32)
        cap_word_lens = np.array([max(len(c.split()), 1) for c in captions_flat], dtype=np.float32)
        truncated_count = 0

        for k in range(m):
            row_ids = ids_np[k]
            active = [int(t) for t in row_ids if t != pad_id and t != eos_id]
            cap_tok_lens[k] = len(active)
            # Truncated if last slot is not pad and not eos (or active length >= 63)
            if row_ids[-1] != pad_id:
                truncated_count += 1
            img_token_sets[img_indices[k]].update(active)

        for s in img_token_sets:
            for tid in s:
                doc_freq[tid] += 1

        idf_map = {tid: math.log((n_img + 1.0) / (df + 1.0)) + 1.0 for tid, df in doc_freq.items()}
        cap_mean_idf = np.zeros(m, dtype=np.float32)
        cap_max_idf = np.zeros(m, dtype=np.float32)
        for k in range(m):
            active = [int(t) for t in ids_np[k] if t != pad_id and t != eos_id]
            if active:
                vals = [idf_map[t] for t in active]
                cap_mean_idf[k] = float(np.mean(vals))
                cap_max_idf[k] = float(np.max(vals))

        # Batch forward through SigLIP 2 text encoder + exact gallery ranking on GPU
        batch_size = 512
        cap_feats = np.zeros((m, 768), dtype=np.float32)
        cap_cos = np.zeros(m, dtype=np.float32)
        cap_ranks = np.zeros(m, dtype=np.int32)

        with torch.no_grad():
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                inp_b = input_ids_all[start:end].to(device)
                t_out = model.text_model(input_ids=inp_b).pooler_output
                t_feat = t_out / t_out.norm(dim=-1, keepdim=True)
                scores = t_feat @ img_feats_gpu.T  # [B, 3600]
                gt_idx = torch.from_numpy(img_indices_np[start:end]).long().to(device)
                gt_scores = scores.gather(1, gt_idx.unsqueeze(1))  # [B, 1]
                # Exact Phase I tie-breaking: strictly greater, or equal with smaller index
                arange_g = torch.arange(n_img, device=device).unsqueeze(0)
                better = (scores > gt_scores) | (
                    (scores == gt_scores) & (arange_g < gt_idx.unsqueeze(1))
                )
                ranks = better.sum(dim=1) + 1

                cap_feats[start:end] = t_feat.cpu().numpy()
                cap_cos[start:end] = gt_scores.squeeze(1).cpu().numpy()
                cap_ranks[start:end] = ranks.cpu().numpy().astype(np.int32)

        # Record Fairlady exact reproduction for en and ja
        if lang in ("en", "ja"):
            mask_fl = img_indices_np == fairlady_idx
            fairlady_check[lang] = {
                "captions": rows[fairlady_idx][lang]["caption"],
                "cosines": [round(float(x), 6) for x in cap_cos[mask_fl]],
                "mean_cosine": round(float(cap_cos[mask_fl].mean()), 6),
                "ranks": [int(x) for x in cap_ranks[mask_fl]],
            }

        # Aggregate within each image (Phase I exact aggregation)
        counts = np.bincount(img_indices_np, minlength=n_img).astype(np.float32)
        per_img_cos[li] = np.bincount(img_indices_np, weights=cap_cos, minlength=n_img) / counts
        per_img_r1[li] = np.bincount(img_indices_np, weights=(cap_ranks == 1), minlength=n_img) / counts
        per_img_r5[li] = np.bincount(img_indices_np, weights=(cap_ranks <= 5), minlength=n_img) / counts
        per_img_r10[li] = np.bincount(img_indices_np, weights=(cap_ranks <= 10), minlength=n_img) / counts
        per_img_rank[li] = np.bincount(img_indices_np, weights=cap_ranks, minlength=n_img) / counts
        per_img_tok_len[li] = np.bincount(img_indices_np, weights=cap_tok_lens, minlength=n_img) / counts
        per_img_mean_idf[li] = np.bincount(img_indices_np, weights=cap_mean_idf, minlength=n_img) / counts
        per_img_max_idf[li] = np.bincount(img_indices_np, weights=cap_max_idf, minlength=n_img) / counts

        # First captions
        f_idx = np.where(is_first_np)[0]
        first_cos[li] = cap_cos[f_idx]
        first_rank[li] = cap_ranks[f_idx]
        text_first_feats[li] = cap_feats[f_idx].astype(np.float16)

        # Per-image mean normalized text embedding
        sum_feats = np.zeros((n_img, 768), dtype=np.float32)
        np.add.at(sum_feats, img_indices_np, cap_feats)
        mean_f = sum_feats / counts[:, None]
        mean_f /= np.maximum(np.linalg.norm(mean_f, axis=1, keepdims=True), 1e-12)
        text_mean_feats[li] = mean_f.astype(np.float16)

        # Matching-locale vs non-matching stats for this language
        match_mask = locales == lang
        nonmatch_mask = ~match_mask
        idf_match = float(per_img_mean_idf[li, match_mask].mean())
        idf_nonmatch = float(per_img_mean_idf[li, nonmatch_mask].mean())
        max_idf_match = float(per_img_max_idf[li, match_mask].mean())
        max_idf_nonmatch = float(per_img_max_idf[li, nonmatch_mask].mean())
        tok_match = float(per_img_tok_len[li, match_mask].mean())
        tok_nonmatch = float(per_img_tok_len[li, nonmatch_mask].mean())

        # Within-language image-level correlation: does caption IDF predict score residual?
        idf_cos_rho = spearmanr_np(per_img_mean_idf[li], per_img_cos[li])
        toklen_cos_rho = spearmanr_np(per_img_tok_len[li], per_img_cos[li])

        lang_token_stats[lang] = {
            "num_captions": int(m),
            "vocab_used": int(len(doc_freq)),
            "mean_tokens": round(float(cap_tok_lens.mean()), 3),
            "mean_chars": round(float(cap_char_lens.mean()), 3),
            "tokens_per_word": round(float((cap_tok_lens / cap_word_lens).mean()), 3),
            "tokens_per_10bytes": round(float((10.0 * cap_tok_lens / np.maximum(cap_byte_lens, 1.0)).mean()), 3),
            "tokens_per_char": round(float((cap_tok_lens / np.maximum(cap_char_lens, 1.0)).mean()), 3),
            "truncation_rate": round(float(truncated_count / m), 5),
            "mean_idf": round(float(per_img_mean_idf[li].mean()), 4),
            "idf_match": round(idf_match, 4),
            "idf_nonmatch": round(idf_nonmatch, 4),
            "idf_match_delta": round(idf_match - idf_nonmatch, 4),
            "max_idf_match_delta": round(max_idf_match - max_idf_nonmatch, 4),
            "tok_match_delta": round(tok_match - tok_nonmatch, 4),
            "within_lang_idf_cos_rho": round(idf_cos_rho, 4),
            "within_lang_toklen_cos_rho": round(toklen_cos_rho, 4),
        }

        if (li + 1) % 6 == 0 or li == n_lang - 1:
            print(
                f"[01] {li+1:2d}/{n_lang} {lang:>3s} | caps={m:5d} | R@1={per_img_r1[li].mean()*100:5.1f}% "
                f"| cos={per_img_cos[li].mean():.4f} | matchΔ={per_img_cos[li, match_mask].mean()-per_img_cos[li, nonmatch_mask].mean():+.4f} "
                f"| idfΔ={idf_match - idf_nonmatch:+.4f} ({time.time()-t_enc:.1f}s)",
                flush=True,
            )

    np.save(RESULTS_DIR / "text_first_features.npy", text_first_feats)
    np.save(RESULTS_DIR / "text_mean_features.npy", text_mean_feats)
    np.savez_compressed(
        RESULTS_DIR / "full_scores_3600x36.npz",
        per_img_cos=per_img_cos,
        per_img_r1=per_img_r1,
        per_img_r5=per_img_r5,
        per_img_r10=per_img_r10,
        per_img_rank=per_img_rank,
        per_img_tok_len=per_img_tok_len,
        per_img_mean_idf=per_img_mean_idf,
        first_cos=first_cos,
        first_rank=first_rank,
    )

    # 3. 36x36 Language x Image Locale Matrix (raw & row z-scored) + Matching-Locale Advantage
    locale_matrix_raw = np.zeros((n_lang, n_lang), dtype=np.float64)
    locale_matrix_r1 = np.zeros((n_lang, n_lang), dtype=np.float64)
    for li, lang in enumerate(ALL_LANGS):
        for lj, loc in enumerate(ALL_LANGS):
            mask = locales == loc
            locale_matrix_raw[li, lj] = float(per_img_cos[li, mask].mean())
            locale_matrix_r1[li, lj] = float(per_img_r1[li, mask].mean())

    row_means = locale_matrix_raw.mean(axis=1, keepdims=True)
    row_stds = locale_matrix_raw.std(axis=1, ddof=0, keepdims=True)
    locale_matrix_z = (locale_matrix_raw - row_means) / np.maximum(row_stds, 1e-12)

    match_deltas = np.zeros(n_lang, dtype=np.float64)
    match_r1_deltas = np.zeros(n_lang, dtype=np.float64)
    for li, lang in enumerate(ALL_LANGS):
        m_mask = locales == lang
        match_deltas[li] = float(per_img_cos[li, m_mask].mean() - per_img_cos[li, ~m_mask].mean())
        match_r1_deltas[li] = float(per_img_r1[li, m_mask].mean() - per_img_r1[li, ~m_mask].mean())

    # 4. Full 3,600-Image Embedding Geometry, Modality Gap, Anisotropy & Variance Decomposition
    print("[01] Computing full 3,600-image modality gap, anisotropy, CKA, and variance decomposition...")
    v_centroid = img_feats.astype(np.float64).mean(axis=0)
    v_centroid_norm = v_centroid / np.linalg.norm(v_centroid)
    v_sum = img_feats.astype(np.float64).sum(axis=0)
    v_anisotropy = float((np.dot(v_sum, v_sum) - n_img) / (n_img * (n_img - 1)))

    # Work in float32 for the [36, 3600, 768] tensor
    T_all = text_first_feats.astype(np.float32)  # [36, 3600, 768]
    lang_centroids = T_all.mean(axis=1).astype(np.float64)  # [36, 768]
    img_centroids = T_all.mean(axis=0).astype(np.float64)   # [3600, 768]
    global_centroid = T_all.mean(axis=(0, 1)).astype(np.float64)  # [768]

    # Exact two-way ANOVA variance decomposition on [36, 3600, 768]
    ss_total = float(np.sum((T_all - global_centroid[None, None, :]) ** 2))
    ss_lang = float(n_img * np.sum((lang_centroids - global_centroid[None, :]) ** 2))
    ss_img = float(n_lang * np.sum((img_centroids - global_centroid[None, :]) ** 2))
    ss_inter = max(0.0, ss_total - ss_lang - ss_img)
    var_decomp = {
        "image_semantic_pct": round(100.0 * ss_img / ss_total, 2),
        "language_identity_pct": round(100.0 * ss_lang / ss_total, 2),
        "interaction_residual_pct": round(100.0 * ss_inter / ss_total, 2),
        "vision_anisotropy": round(v_anisotropy, 4),
    }
    print(f"[01] Variance decomposition (3600 x 36): {var_decomp}")

    # Per-language geometry metrics
    lang_geom: dict[str, dict[str, Any]] = {}
    en_idx = lang_to_idx["en"]
    for li, lang in enumerate(ALL_LANGS):
        X = T_all[li].astype(np.float64)  # [3600, 768]
        mu = lang_centroids[li]
        mu_unit = mu / np.linalg.norm(mu)
        # Exact O(N) mean pairwise cosine across all 6.48M pairs
        s_vec = X.sum(axis=0)
        aniso = float((np.dot(s_vec, s_vec) - n_img) / (n_img * (n_img - 1)))
        mod_gap_l2 = float(np.linalg.norm(v_centroid - mu))
        mod_gap_cos = float(np.dot(v_centroid_norm, mu_unit))
        # Effective dimensionality (participation ratio of centered covariance eigenvalues)
        Xc = X - mu[None, :]
        _, S, _ = np.linalg.svd(Xc, full_matrices=False)
        eig = (S**2) / n_img
        eff_dim = float((eig.sum() ** 2) / np.sum(eig**2))
        # Same-image alignment with English
        align_en = float(np.sum(T_all[li] * T_all[en_idx], axis=1).mean())
        lang_geom[lang] = {
            "modality_gap_l2": round(mod_gap_l2, 4),
            "modality_gap_cos": round(mod_gap_cos, 4),
            "anisotropy": round(aniso, 4),
            "eff_dim": round(eff_dim, 2),
            "align_with_en": round(align_en, 4),
            "centroid_norm": round(float(np.linalg.norm(mu)), 4),
        }

    # 36x36 same-image cross-lingual cosine & centroid cosine & PCA of language centroids (3,600 images!)
    cross_lang_cos = np.zeros((n_lang, n_lang), dtype=np.float64)
    for i in range(n_lang):
        cross_lang_cos[i, i] = 1.0
        for j in range(i + 1, n_lang):
            val = float(np.sum(T_all[i] * T_all[j], axis=1).mean())
            cross_lang_cos[i, j] = cross_lang_cos[j, i] = val

    centroid_pca_coords, centroid_pca_evr, _ = pca_project(lang_centroids, k=3)

    # Cross-modal offset alignment: do language text offsets align with visual locale offsets?
    V_all64 = img_feats.astype(np.float64)
    v_loc_off = np.array([V_all64[locales == loc].mean(axis=0) - v_centroid for loc in ALL_LANGS])
    t_lang_off = lang_centroids - global_centroid[None, :]
    v_off_u = v_loc_off / np.maximum(np.linalg.norm(v_loc_off, axis=1, keepdims=True), 1e-12)
    t_off_u = t_lang_off / np.maximum(np.linalg.norm(t_lang_off, axis=1, keepdims=True), 1e-12)
    align_cos_mat = t_off_u @ v_off_u.T
    dot_boost_diag = np.sum(t_lang_off * v_loc_off, axis=1)

    # 5. Held-Out Causal Language-Subspace Ablation (1,800 fit / 1,800 held-out test, stratified 50/locale)
    print("[01] Running held-out causal language-subspace projection ablation (1,800 fit / 1,800 test)...")
    rng = np.random.default_rng(SEED)
    fit_mask = np.zeros(n_img, dtype=bool)
    for loc in ALL_LANGS:
        loc_idx = np.where(locales == loc)[0]
        chosen = rng.choice(loc_idx, size=50, replace=False)
        fit_mask[chosen] = True
    test_mask = ~fit_mask
    test_indices = np.where(test_mask)[0]
    test_locales = locales[test_mask]

    # Fit language centroids strictly on the 1,800 fit images
    fit_centroids = T_all[:, fit_mask, :].mean(axis=1).astype(np.float64)  # [36, 768]
    fit_global_mean = fit_centroids.mean(axis=0)
    fit_offsets = fit_centroids - fit_global_mean[None, :]  # [36, 768]
    _, S_lang, Vt_lang = np.linalg.svd(fit_offsets, full_matrices=False)  # Vt_lang: [36, 768]

    k_list = [0, 1, 2, 4, 8, 16, 24, 35]
    subspace_ablation: list[dict[str, Any]] = []
    img_gpu_f32 = img_feats_gpu  # [3600, 768]
    gt_test_gpu = torch.from_numpy(test_indices).long().to(device)
    arange_g = torch.arange(n_img, device=device).unsqueeze(0)

    for k in k_list:
        if k == 0:
            proj_mat = None
        else:
            U_k = torch.from_numpy(Vt_lang[:k].astype(np.float32)).to(device)  # [k, 768]
            proj_mat = U_k

        r1_per_lang = []
        cos_per_lang = []
        match_delta_per_lang = []
        script_r1: dict[str, list[float]] = {}

        with torch.no_grad():
            for li, lang in enumerate(ALL_LANGS):
                X_test = torch.from_numpy(T_all[li, test_mask, :]).to(device)  # [1800, 768]
                if proj_mat is not None:
                    # Remove projection onto top-k language-centroid PCs
                    X_test = X_test - (X_test @ proj_mat.T) @ proj_mat
                    X_test = X_test / X_test.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                scores = X_test @ img_gpu_f32.T  # [1800, 3600]
                gt_s = scores.gather(1, gt_test_gpu.unsqueeze(1))
                better = (scores > gt_s) | ((scores == gt_s) & (arange_g < gt_test_gpu.unsqueeze(1)))
                ranks = (better.sum(dim=1) + 1).cpu().numpy()
                gt_s_np = gt_s.squeeze(1).cpu().numpy()

                r1 = float((ranks == 1).mean())
                r1_per_lang.append(r1)
                cos_per_lang.append(float(gt_s_np.mean()))
                m_m = test_locales == lang
                match_delta_per_lang.append(float(gt_s_np[m_m].mean() - gt_s_np[~m_m].mean()))
                sc = LANG_META[lang]["script"]
                script_r1.setdefault(sc, []).append(r1)

        subspace_ablation.append({
            "k_removed": k,
            "mean_r1": round(float(np.mean(r1_per_lang)), 5),
            "mean_cos": round(float(np.mean(cos_per_lang)), 5),
            "mean_match_delta": round(float(np.mean(match_delta_per_lang)), 5),
            "positive_match_locales": int(sum(d > 0 for d in match_delta_per_lang)),
            "en_r1": round(float(r1_per_lang[lang_to_idx["en"]]), 5),
            "ja_r1": round(float(r1_per_lang[lang_to_idx["ja"]]), 5),
            "ja_match_delta": round(float(match_delta_per_lang[lang_to_idx["ja"]]), 5),
            "script_r1": {sc: round(float(np.mean(v)), 5) for sc, v in script_r1.items()},
        })
        print(
            f"[01] Subspace removal k={k:2d} | R@1={subspace_ablation[-1]['mean_r1']*100:5.2f}% "
            f"| EN={subspace_ablation[-1]['en_r1']*100:5.2f}% | JA={subspace_ablation[-1]['ja_r1']*100:5.2f}% "
            f"| matchΔ={subspace_ablation[-1]['mean_match_delta']:+.5f} ({subspace_ablation[-1]['positive_match_locales']}/36)",
            flush=True,
        )

    # Also test direct per-language centroid centering (alpha sweep 0..1) on held-out 1800
    centroid_shift_ablation: list[dict[str, Any]] = []
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        r1_per_lang = []
        match_delta_per_lang = []
        with torch.no_grad():
            for li, lang in enumerate(ALL_LANGS):
                X_test = torch.from_numpy(T_all[li, test_mask, :]).to(device)
                offset = torch.from_numpy(fit_offsets[li].astype(np.float32)).to(device)
                X_mod = X_test - alpha * offset.unsqueeze(0)
                X_mod = X_mod / X_mod.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                scores = X_mod @ img_gpu_f32.T
                gt_s = scores.gather(1, gt_test_gpu.unsqueeze(1))
                better = (scores > gt_s) | ((scores == gt_s) & (arange_g < gt_test_gpu.unsqueeze(1)))
                ranks = (better.sum(dim=1) + 1).cpu().numpy()
                gt_s_np = gt_s.squeeze(1).cpu().numpy()
                r1_per_lang.append(float((ranks == 1).mean()))
                m_m = test_locales == lang
                match_delta_per_lang.append(float(gt_s_np[m_m].mean() - gt_s_np[~m_m].mean()))
        centroid_shift_ablation.append({
            "alpha": alpha,
            "mean_r1": round(float(np.mean(r1_per_lang)), 5),
            "mean_match_delta": round(float(np.mean(match_delta_per_lang)), 5),
            "positive_match_locales": int(sum(d > 0 for d in match_delta_per_lang)),
            "en_r1": round(float(r1_per_lang[lang_to_idx["en"]]), 5),
            "ja_r1": round(float(r1_per_lang[lang_to_idx["ja"]]), 5),
        })
        print(
            f"[01] Centroid shift α={alpha:.2f} | R@1={centroid_shift_ablation[-1]['mean_r1']*100:5.2f}% "
            f"| JA={centroid_shift_ablation[-1]['ja_r1']*100:5.2f}% "
            f"| matchΔ={centroid_shift_ablation[-1]['mean_match_delta']:+.5f} ({centroid_shift_ablation[-1]['positive_match_locales']}/36)",
            flush=True,
        )

    # 6. Cross-language correlations testing H1 (Lexical/Tokenizer) & H2 (Geometry)
    r1_vec = np.array([per_img_r1[i].mean() for i in range(n_lang)])
    cos_vec = np.array([per_img_cos[i].mean() for i in range(n_lang)])
    fert_vec = np.array([lang_token_stats[l]["tokens_per_word"] for l in ALL_LANGS])
    tok_vec = np.array([lang_token_stats[l]["mean_tokens"] for l in ALL_LANGS])
    idf_delta_vec = np.array([lang_token_stats[l]["idf_match_delta"] for l in ALL_LANGS])
    max_idf_delta_vec = np.array([lang_token_stats[l]["max_idf_match_delta"] for l in ALL_LANGS])
    tok_delta_vec = np.array([lang_token_stats[l]["tok_match_delta"] for l in ALL_LANGS])
    gap_vec = np.array([lang_geom[l]["modality_gap_l2"] for l in ALL_LANGS])
    aniso_vec = np.array([lang_geom[l]["anisotropy"] for l in ALL_LANGS])
    effdim_vec = np.array([lang_geom[l]["eff_dim"] for l in ALL_LANGS])

    cross_lang_correlations = {
        "fertility_vs_r1_spearman": round(spearmanr_np(fert_vec, r1_vec), 4),
        "mean_tokens_vs_r1_spearman": round(spearmanr_np(tok_vec, r1_vec), 4),
        "idf_delta_vs_match_cos_delta_spearman": round(spearmanr_np(idf_delta_vec, match_deltas), 4),
        "idf_delta_vs_match_cos_delta_pearson": round(pearsonr_np(idf_delta_vec, match_deltas), 4),
        "max_idf_delta_vs_match_cos_delta_spearman": round(spearmanr_np(max_idf_delta_vec, match_deltas), 4),
        "tok_delta_vs_match_cos_delta_spearman": round(spearmanr_np(tok_delta_vec, match_deltas), 4),
        "modality_gap_vs_r1_spearman": round(spearmanr_np(gap_vec, r1_vec), 4),
        "anisotropy_vs_r1_spearman": round(spearmanr_np(aniso_vec, r1_vec), 4),
        "eff_dim_vs_r1_spearman": round(spearmanr_np(effdim_vec, r1_vec), 4),
    }
    print("[01] Cross-language correlations:", cross_lang_correlations)

    # 7. Select 48-Image Deep Microscope Cohort (36 unbiased stratified random + 12 diagnostic spotlights)
    # Use deterministic seed for 1 random image per locale (excluding Fairlady so spotlight stays separate)
    rng_cohort = np.random.default_rng(20261111)
    random_36_ids: list[dict[str, Any]] = []
    for loc in ALL_LANGS:
        cand = [i for i in range(n_img) if locales[i] == loc and image_ids[i] != FAIRLADY_ID]
        pick = int(rng_cohort.choice(cand))
        random_36_ids.append({
            "image_idx": pick,
            "image_id": image_ids[pick],
            "locale": loc,
            "group": "random_36",
            "tag": f"Random sample ({LANG_META[loc]['name']} locale)",
        })
    used_set = {c["image_idx"] for c in random_36_ids}

    # Diagnostic Spotlight 12: explicit quantitative selection rules!
    spotlights: list[dict[str, Any]] = [
        {
            "image_idx": fairlady_idx,
            "image_id": FAIRLADY_ID,
            "locale": "ja",
            "group": "spotlight_12",
            "tag": "Phase I Anchor — Fairlady Z (JA >> EN)",
            "focus_langs": ["ja", "en"],
        }
    ]
    used_set.add(fairlady_idx)

    def pick_best(score_arr: np.ndarray, mask: np.ndarray, tag: str, focus: list[str]) -> None:
        valid = np.where(mask)[0]
        order = valid[np.argsort(-score_arr[valid])]
        for idx in order:
            idx = int(idx)
            if idx not in used_set:
                used_set.add(idx)
                spotlights.append({
                    "image_idx": idx,
                    "image_id": image_ids[idx],
                    "locale": str(locales[idx]),
                    "group": "spotlight_12",
                    "tag": tag,
                    "focus_langs": focus,
                })
                return

    # 2. Strongest English win over Japanese on a Japanese-locale image (reversal!)
    pick_best(
        first_cos[lang_to_idx["en"]] - first_cos[lang_to_idx["ja"]],
        (locales == "ja") & (first_rank[lang_to_idx["en"]] == 1) & (first_rank[lang_to_idx["ja"]] >= 15),
        "JA-locale Reversal (EN Rank 1, JA fails)",
        ["en", "ja"],
    )
    # 3. Strongest Japanese win over English (besides Fairlady) where JA Rank 1 and EN fails
    pick_best(
        first_cos[lang_to_idx["ja"]] - first_cos[lang_to_idx["en"]],
        (locales == "ja") & (first_rank[lang_to_idx["ja"]] == 1) & (first_rank[lang_to_idx["en"]] >= 5),
        "JA Local Advantage (JA Rank 1, EN misses)",
        ["ja", "en"],
    )
    # 4. French Negative Counterexample (FR locale where EN/DE crush FR!)
    pick_best(
        first_cos[lang_to_idx["en"]] - first_cos[lang_to_idx["fr"]],
        (locales == "fr") & (first_rank[lang_to_idx["en"]] == 1) & (first_rank[lang_to_idx["fr"]] >= 10),
        "FR Negative Counterexample (EN beats local FR)",
        ["fr", "en"],
    )
    # 5. Hindi Negative Counterexample (HI locale where EN beats HI)
    pick_best(
        first_cos[lang_to_idx["en"]] - first_cos[lang_to_idx["hi"]],
        (locales == "hi") & (first_rank[lang_to_idx["en"]] == 1) & (first_rank[lang_to_idx["hi"]] >= 20),
        "HI Negative Counterexample (EN beats local HI)",
        ["hi", "en"],
    )
    # 6. Arabic Matching-Locale Win (AR Rank 1, EN struggles)
    pick_best(
        first_cos[lang_to_idx["ar"]] - first_cos[lang_to_idx["en"]],
        (locales == "ar") & (first_rank[lang_to_idx["ar"]] <= 3) & (first_rank[lang_to_idx["en"]] >= 5),
        "Arabic Local Win (AR beats EN)",
        ["ar", "en"],
    )
    # 7. Chinese Matching-Locale Win (ZH Rank 1, EN struggles)
    pick_best(
        first_cos[lang_to_idx["zh"]] - first_cos[lang_to_idx["en"]],
        (locales == "zh") & (first_rank[lang_to_idx["zh"]] == 1) & (first_rank[lang_to_idx["en"]] >= 5),
        "Chinese Local Win (ZH beats EN)",
        ["zh", "en"],
    )
    # 8. German Top Precision Win (DE >> EN on DE locale)
    pick_best(
        first_cos[lang_to_idx["de"]] - first_cos[lang_to_idx["en"]],
        (locales == "de") & (first_rank[lang_to_idx["de"]] == 1) & (first_rank[lang_to_idx["en"]] >= 5),
        "German Precision Win (DE beats EN)",
        ["de", "en"],
    )
    # 9. Korean Local Win (KO >> EN on KO locale)
    pick_best(
        first_cos[lang_to_idx["ko"]] - first_cos[lang_to_idx["en"]],
        (locales == "ko") & (first_rank[lang_to_idx["ko"]] <= 3) & (first_rank[lang_to_idx["en"]] >= 5),
        "Korean Local Win (KO beats EN)",
        ["ko", "en"],
    )
    # 10. Russian Local Win (RU >> EN on RU locale)
    pick_best(
        first_cos[lang_to_idx["ru"]] - first_cos[lang_to_idx["en"]],
        (locales == "ru") & (first_rank[lang_to_idx["ru"]] == 1) & (first_rank[lang_to_idx["en"]] >= 5),
        "Russian Local Win (RU beats EN)",
        ["ru", "en"],
    )
    # 11. Spanish Local Win (ES >> EN on ES locale)
    pick_best(
        first_cos[lang_to_idx["es"]] - first_cos[lang_to_idx["en"]],
        (locales == "es") & (first_rank[lang_to_idx["es"]] == 1) & (first_rank[lang_to_idx["en"]] >= 5),
        "Spanish Local Win (ES beats EN)",
        ["es", "en"],
    )
    # 12. Universal Agreement Benchmark (ALL 10 deep languages achieve Rank 1!)
    deep_idx = [lang_to_idx[l] for l in DEEP_LANGS]
    all10_r1 = np.all(first_rank[deep_idx] == 1, axis=0)
    pick_best(
        first_cos[deep_idx].mean(axis=0),
        all10_r1,
        "Universal Consensus (All 10 langs Rank 1)",
        ["en", "ja"],
    )

    cohort = spotlights + random_36_ids
    print(f"[01] Selected {len(cohort)} cohort images ({len(spotlights)} spotlights + {len(random_36_ids)} random).")
    for s in spotlights:
        i = s["image_idx"]
        print(
            f"     Spotlight: {s['image_id']} ({s['locale']}) — {s['tag']} | "
            f"EN: {rows[i]['en']['caption'][0][:55]!r} (r={first_rank[lang_to_idx['en'], i]})"
        )

    # Strictly cross-validated offset alignment (fit text offsets on 1,800, visual locale offsets on disjoint 1,800)
    v_g_te = V_all64[test_mask].mean(axis=0)
    v_off_te = np.array([V_all64[test_mask & (locales == loc)].mean(axis=0) - v_g_te for loc in ALL_LANGS])
    cv_cos_diag = np.sum(
        (fit_offsets / np.maximum(np.linalg.norm(fit_offsets, axis=1, keepdims=True), 1e-12))
        * (v_off_te / np.maximum(np.linalg.norm(v_off_te, axis=1, keepdims=True), 1e-12)),
        axis=1,
    )
    cv_dot_diag = np.sum(fit_offsets * v_off_te, axis=1)

    # Assemble clean JSON summary for explorer, notebook & report
    languages_summary = []
    for li, lang in enumerate(ALL_LANGS):
        languages_summary.append({
            "code": lang,
            "name": LANG_META[lang]["name"],
            "native": LANG_META[lang]["native"],
            "script": LANG_META[lang]["script"],
            "dir": LANG_META[lang]["dir"],
            "is_deep": lang in DEEP_LANGS,
            "r1": round(float(per_img_r1[li].mean()), 5),
            "r5": round(float(per_img_r5[li].mean()), 5),
            "r10": round(float(per_img_r10[li].mean()), 5),
            "mean_rank": round(float(per_img_rank[li].mean()), 2),
            "mean_cos": round(float(per_img_cos[li].mean()), 5),
            "match_cos_delta": round(float(match_deltas[li]), 5),
            "match_r1_delta": round(float(match_r1_deltas[li]), 5),
            "pca_3600": [round(float(x), 5) for x in centroid_pca_coords[li]],
            "text_vis_offset_cos": round(float(align_cos_mat[li, li]), 4),
            "text_vis_offset_dot": round(float(dot_boost_diag[li]), 5),
            "cv_text_vis_offset_cos": round(float(cv_cos_diag[li]), 4),
            "cv_text_vis_offset_dot": round(float(cv_dot_diag[li]), 5),
            **lang_token_stats[lang],
            **lang_geom[lang],
        })

    landscape_json = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REV,
        "num_images": n_img,
        "num_languages": n_lang,
        "total_captions": int(sum(s["num_captions"] for s in lang_token_stats.values())),
        "positive_match_locales": int(np.sum(match_deltas > 0)),
        "mean_match_cos_delta": round(float(match_deltas.mean()), 5),
        "fairlady_reproduction": fairlady_check,
        "variance_decomposition": var_decomp,
        "cross_language_correlations": cross_lang_correlations,
        "offset_alignment_discovery": {
            "positive_diag_count": int((np.diag(align_cos_mat) > 0).sum()),
            "mean_diag_cos": round(float(np.diag(align_cos_mat).mean()), 4),
            "mean_offdiag_cos": round(float((align_cos_mat.sum() - np.diag(align_cos_mat).sum()) / (36 * 35)), 4),
            "mean_dot_boost": round(float(dot_boost_diag.mean()), 5),
            "observed_mean_match_delta": round(float(match_deltas.mean()), 5),
            "explained_share_pct": round(100.0 * float(dot_boost_diag.mean()) / float(match_deltas.mean()), 1),
            "dot_vs_match_pearson_r": round(pearsonr_np(dot_boost_diag, match_deltas), 4),
            "dot_vs_match_spearman_rho": round(spearmanr_np(dot_boost_diag, match_deltas), 4),
            "cv_positive_diag_count": int((cv_cos_diag > 0).sum()),
            "cv_mean_diag_cos": round(float(cv_cos_diag.mean()), 4),
            "cv_dot_vs_match_pearson_r": round(pearsonr_np(cv_dot_diag, match_deltas), 4),
            "align_cos_matrix_36x36": [[round(float(v), 3) for v in row] for row in align_cos_mat],
        },
        "centroid_pca_evr": [round(float(x), 4) for x in centroid_pca_evr],
        "subspace_ablation": subspace_ablation,
        "centroid_shift_ablation": centroid_shift_ablation,
        "languages": languages_summary,
        "locale_matrix_raw": [[round(float(v), 5) for v in row] for row in locale_matrix_raw],
        "locale_matrix_z": [[round(float(v), 3) for v in row] for row in locale_matrix_z],
        "cross_lang_cos": [[round(float(v), 4) for v in row] for row in cross_lang_cos],
        "split_fit_size": int(fit_mask.sum()),
        "split_test_size": int(test_mask.sum()),
        "elapsed_seconds": round(time.time() - t_start, 2),
    }

    save_json(RESULTS_DIR / "landscape_summary.json", landscape_json)
    save_json(RESULTS_DIR / "cohort.json", cohort)
    print(f"[01] Done in {time.time() - t_start:.1f}s! Saved landscape_summary.json and cohort.json.")


if __name__ == "__main__":
    main()
