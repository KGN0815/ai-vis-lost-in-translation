"""Pillar 2: 12-Layer Text & Vision Transformer mechanistic trajectory (L0..L12),
Language-ID probes, True Logit Lens, Matching-Locale emergence, Procrustes-aligned
36-language constellation paths, and 12-Head MAP Vision Pooling Head anatomy.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ALL_LANGS,
    DEEP_LANGS,
    FAIRLADY_ID,
    LANG_META,
    RESULTS_DIR,
    SEED,
    load_model_and_processor,
    load_rgb_image,
    load_xm3600,
    pca_project,
    procrustes_align,
    save_json,
)


def fit_ridge_classifier_gpu(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    lam: float = 10.0,
) -> float:
    """Closed-form L2-regularized one-vs-all linear probe on GPU (fast, deterministic)."""
    # Standardize using train stats
    mu = X_train.mean(dim=0, keepdim=True)
    sd = X_train.std(dim=0, keepdim=True).clamp(min=1e-6)
    Xtr = (X_train - mu) / sd
    Xte = (X_test - mu) / sd
    # Add bias column
    ones_tr = torch.ones((Xtr.shape[0], 1), device=Xtr.device, dtype=Xtr.dtype)
    ones_te = torch.ones((Xte.shape[0], 1), device=Xte.device, dtype=Xte.dtype)
    Xtr = torch.cat([Xtr, ones_tr], dim=1)
    Xte = torch.cat([Xte, ones_te], dim=1)

    Ytr = F.one_hot(y_train, num_classes=num_classes).to(Xtr.dtype)
    D = Xtr.shape[1]
    reg = torch.eye(D, device=Xtr.device, dtype=Xtr.dtype) * lam
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ Ytr)
    preds = (Xte @ W).argmax(dim=1)
    return float((preds == y_test).float().mean().item())


def fit_ridge_vision_map_gpu(
    X_train: torch.Tensor,
    V_train: torch.Tensor,
    X_test: torch.Tensor,
    lam: float = 50.0,
) -> torch.Tensor:
    """Linear ridge projection from layer-L text states to final vision space."""
    mu = X_train.mean(dim=0, keepdim=True)
    Xtr = X_train - mu
    Xte = X_test - mu
    ones_tr = torch.ones((Xtr.shape[0], 1), device=Xtr.device, dtype=Xtr.dtype)
    ones_te = torch.ones((Xte.shape[0], 1), device=Xte.device, dtype=Xte.dtype)
    Xtr = torch.cat([Xtr, ones_tr], dim=1)
    Xte = torch.cat([Xte, ones_te], dim=1)
    D = Xtr.shape[1]
    reg = torch.eye(D, device=Xtr.device, dtype=Xtr.dtype) * lam
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ V_train)
    pred = Xte @ W
    return pred / pred.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@torch.no_grad()
def forward_text_all_layers(model, input_ids: torch.Tensor, pad_id: int, eos_id: int):
    """Run text encoder returning all 13 layer states (pos -1 & active mean) + last-token attn share."""
    h = model.text_model.embeddings(input_ids=input_ids)
    active_mask = (input_ids != pad_id) & (input_ids != eos_id)  # [B, 64]
    eos_mask = input_ids == eos_id
    active_f = active_mask.float()
    active_denom = active_f.sum(dim=1, keepdim=True).clamp(min=1.0)

    pos_last_states = [h[:, -1, :].detach()]
    mean_active_states = [((h * active_f.unsqueeze(-1)).sum(dim=1) / active_denom).detach()]
    attn_to_active = []
    attn_to_eos = []

    for layer in model.text_model.encoder.layers:
        residual = h
        ln1 = layer.layer_norm1(h)
        attn_out, attn_w = layer.self_attn(hidden_states=ln1, attention_mask=None)
        h = residual + attn_out
        residual = h
        h = residual + layer.mlp(layer.layer_norm2(h))

        pos_last_states.append(h[:, -1, :].detach())
        mean_active_states.append(((h * active_f.unsqueeze(-1)).sum(dim=1) / active_denom).detach())

        # attn_w: [B, 12, 64, 64] — look at query = pos 63 (the pooling token!)
        q_last = attn_w[:, :, -1, :].mean(dim=1)  # [B, 64]
        attn_to_active.append(float((q_last * active_f).sum(dim=1).mean().item()))
        attn_to_eos.append(float((q_last * eos_mask.float()).sum(dim=1).mean().item()))

    # Also compute true final head output for verification
    final_pool = model.text_model.head(model.text_model.final_layer_norm(h)[:, -1, :])
    return pos_last_states, mean_active_states, attn_to_active, attn_to_eos, final_pool


@torch.no_grad()
def forward_vision_all_layers(model, pixel_values: torch.Tensor):
    """Run vision encoder returning Vision Logit Lens pooled outputs at L0..L12 + 12-head MAP weights."""
    h = model.vision_model.embeddings(pixel_values)
    logit_lens_pools = []
    # L0 through L12
    for li in range(13):
        if li > 0:
            layer = model.vision_model.encoder.layers[li - 1]
            h = layer(h, attention_mask=None)
        h_ln = model.vision_model.post_layernorm(h)
        pool = model.vision_model.head(h_ln)
        pool = pool / pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        logit_lens_pools.append(pool.detach())

    # Exact 12-head MAP attention weights at final layer L12
    h_ln = model.vision_model.post_layernorm(h)
    probe = model.vision_model.head.probe.repeat(h_ln.shape[0], 1, 1)
    _, map_attn_w = model.vision_model.head.attention(
        probe, h_ln, h_ln, need_weights=True, average_attn_weights=False
    )  # [B, 12, 1, 256]
    return logit_lens_pools, map_attn_w.squeeze(2).detach()


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_xm3600()
    n_img = len(rows)
    n_lang = len(ALL_LANGS)
    locales = np.array([r["image/locale"] for r in rows])
    image_ids = [r["image/key"] for r in rows]
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    gallery_v = np.load(RESULTS_DIR / "gallery_image_features.npy")  # [3600, 768]
    gallery_v_gpu = torch.from_numpy(gallery_v).to(device)
    text_first = np.load(RESULTS_DIR / "text_first_features.npy").astype(np.float32)  # [36, 3600, 768]

    # Deterministic stratified 360-image sample: 10 per locale (5 train / 5 test)
    rng = np.random.default_rng(SEED + 2)
    sample_idx_list: list[int] = []
    is_train_list: list[bool] = []
    for loc in ALL_LANGS:
        cands = np.where(locales == loc)[0]
        picked = rng.choice(cands, size=10, replace=False)
        for k, idx in enumerate(picked):
            sample_idx_list.append(int(idx))
            is_train_list.append(k < 5)
    sample_idx = np.array(sample_idx_list, dtype=np.int32)
    sample_locales = locales[sample_idx]
    train_mask = np.array(is_train_list, dtype=bool)
    test_mask = ~train_mask
    n_s = len(sample_idx)
    print(f"[02] Stratified sample: {n_s} images ({train_mask.sum()} train, {test_mask.sum()} test) x 36 languages = {n_s * n_lang} captions")

    model, processor = load_model_and_processor(device=device, eager=True)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id

    # 1. Extract all 13 Text Transformer layers for 360 images x 36 languages
    print("[02] Extracting Text Transformer layers L0..L12...")
    # Store float16 on CPU: [13, 36, 360, 768] (~260 MB each, super clean!)
    pos_last_all = np.zeros((13, n_lang, n_s, 768), dtype=np.float16)
    mean_act_all = np.zeros((13, n_lang, n_s, 768), dtype=np.float16)
    attn_active_layers = np.zeros((n_lang, 12), dtype=np.float64)
    attn_eos_layers = np.zeros((n_lang, 12), dtype=np.float64)

    batch_size = 180
    for li, lang in enumerate(ALL_LANGS):
        caps = [rows[idx][lang]["caption"][0].lower() for idx in sample_idx]
        ids_all = tok(caps, padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"]
        a_act_sum = np.zeros(12, dtype=np.float64)
        a_eos_sum = np.zeros(12, dtype=np.float64)
        n_batches = 0
        for start in range(0, n_s, batch_size):
            end = min(start + batch_size, n_s)
            inp = ids_all[start:end].to(device)
            pl, ma, aa, ae, _ = forward_text_all_layers(model, inp, pad_id, eos_id)
            for layer_i in range(13):
                pos_last_all[layer_i, li, start:end] = pl[layer_i].cpu().numpy().astype(np.float16)
                mean_act_all[layer_i, li, start:end] = ma[layer_i].cpu().numpy().astype(np.float16)
            a_act_sum += np.array(aa) * (end - start)
            a_eos_sum += np.array(ae) * (end - start)
            n_batches += (end - start)
        attn_active_layers[li] = a_act_sum / n_batches
        attn_eos_layers[li] = a_eos_sum / n_batches
        if (li + 1) % 9 == 0 or li == n_lang - 1:
            print(f"[02] Text layers {li+1}/{n_lang} ({lang}) done ({time.time()-t0:.1f}s)", flush=True)

    # 2. Analyze each Text Layer L0..L12
    print("[02] Running Language-ID probes, True Logit Lens, Aligned Retrieval, Variance Decomp & Constellations across L0..L12...")
    ln_final = model.text_model.final_layer_norm
    head_final = model.text_model.head

    y_train_lang = torch.arange(n_lang, device=device).repeat_interleave(int(train_mask.sum()))
    y_test_lang = torch.arange(n_lang, device=device).repeat_interleave(int(test_mask.sum()))

    test_img_indices_gpu = torch.from_numpy(sample_idx[test_mask]).long().to(device)
    train_img_indices_gpu = torch.from_numpy(sample_idx[train_mask]).long().to(device)
    test_locales = sample_locales[test_mask]
    arange_g = torch.arange(n_img, device=device).unsqueeze(0)

    # Target vision embeddings for aligned probe
    V_train_rep = gallery_v_gpu[train_img_indices_gpu].repeat(n_lang, 1)  # [36*180, 768]

    text_layer_metrics: list[dict[str, Any]] = []
    raw_centroids_per_layer: list[np.ndarray] = []  # [13] each [36, 768] (active-mean for L0..11, projected head for L12)

    for layer_i in range(13):
        # Active-mean states [36, 360, 768] and pos-last states [36, 360, 768]
        H_act = mean_act_all[layer_i].astype(np.float32)
        H_pos = pos_last_all[layer_i].astype(np.float32)

        # Normalize per-sample for variance decomposition
        H_act_n = H_act / np.maximum(np.linalg.norm(H_act, axis=-1, keepdims=True), 1e-12)
        H_pos_n = H_pos / np.maximum(np.linalg.norm(H_pos, axis=-1, keepdims=True), 1e-12)

        def var_decomp_3d(A: np.ndarray) -> tuple[float, float, float]:
            g = A.mean(axis=(0, 1))
            lc = A.mean(axis=1)
            ic = A.mean(axis=0)
            sst = float(np.sum((A - g[None, None, :]) ** 2))
            if sst <= 1e-12:
                return 0.0, 0.0, 0.0
            ssl = float(A.shape[1] * np.sum((lc - g[None, :]) ** 2))
            ssi = float(A.shape[0] * np.sum((ic - g[None, :]) ** 2))
            ssint = max(0.0, sst - ssl - ssi)
            return 100.0 * ssi / sst, 100.0 * ssl / sst, 100.0 * ssint / sst

        act_img_pct, act_lang_pct, act_int_pct = var_decomp_3d(H_act_n)
        pos_img_pct, pos_lang_pct, pos_int_pct = var_decomp_3d(H_pos_n)

        # Language-ID Linear Probe (held-out 180 images x 36 langs = 6,480 test samples!)
        Xtr_act = torch.from_numpy(H_act[:, train_mask, :].reshape(-1, 768)).to(device)
        Xte_act = torch.from_numpy(H_act[:, test_mask, :].reshape(-1, 768)).to(device)
        lang_acc_act = fit_ridge_classifier_gpu(Xtr_act, y_train_lang, Xte_act, y_test_lang, n_lang, lam=25.0)

        Xtr_pos = torch.from_numpy(H_pos[:, train_mask, :].reshape(-1, 768)).to(device)
        Xte_pos = torch.from_numpy(H_pos[:, test_mask, :].reshape(-1, 768)).to(device)
        lang_acc_pos = fit_ridge_classifier_gpu(Xtr_pos, y_train_lang, Xte_pos, y_test_lang, n_lang, lam=25.0)

        # True SigLIP Logit Lens (apply final_layer_norm + head directly to pos-last AND active-mean!)
        with torch.no_grad():
            lens_pos_all = head_final(ln_final(torch.from_numpy(H_pos).to(device)))
            lens_pos_all = lens_pos_all / lens_pos_all.norm(dim=-1, keepdim=True).clamp(min=1e-12)  # [36, 360, 768]

            # Evaluate Logit Lens Recall@1 and Matching-Locale Delta on ALL 360 images against full 3,600 gallery
            ll_r1 = []
            ll_cos = []
            ll_match_delta = []
            ll_script_r1: dict[str, list[float]] = {}
            full_s_idx_gpu = torch.from_numpy(sample_idx).long().to(device)

            for li, lang in enumerate(ALL_LANGS):
                scores = lens_pos_all[li] @ gallery_v_gpu.T  # [360, 3600]
                gt_s = scores.gather(1, full_s_idx_gpu.unsqueeze(1))
                better = (scores > gt_s) | ((scores == gt_s) & (arange_g < full_s_idx_gpu.unsqueeze(1)))
                ranks = (better.sum(dim=1) + 1).cpu().numpy()
                gt_np = gt_s.squeeze(1).cpu().numpy()
                r1 = float((ranks == 1).mean())
                ll_r1.append(r1)
                ll_cos.append(float(gt_np.mean()))
                mm = sample_locales == lang
                ll_match_delta.append(float(gt_np[mm].mean() - gt_np[~mm].mean()))
                ll_script_r1.setdefault(LANG_META[lang]["script"], []).append(r1)

            # Held-out Linear-Aligned Retrieval Probe (from active-mean -> vision space!)
            pred_v = fit_ridge_vision_map_gpu(Xtr_act, V_train_rep, Xte_act, lam=100.0)  # [36*180, 768]
            pred_v = pred_v.view(n_lang, int(test_mask.sum()), 768)
            al_r1 = []
            al_match_delta = []
            al_script_r1: dict[str, list[float]] = {}
            for li, lang in enumerate(ALL_LANGS):
                scores = pred_v[li] @ gallery_v_gpu.T  # [180, 3600]
                gt_s = scores.gather(1, test_img_indices_gpu.unsqueeze(1))
                better = (scores > gt_s) | ((scores == gt_s) & (arange_g < test_img_indices_gpu.unsqueeze(1)))
                ranks = (better.sum(dim=1) + 1).cpu().numpy()
                gt_np = gt_s.squeeze(1).cpu().numpy()
                r1 = float((ranks == 1).mean())
                al_r1.append(r1)
                mm = test_locales == lang
                al_match_delta.append(float(gt_np[mm].mean() - gt_np[~mm].mean()))
                al_script_r1.setdefault(LANG_META[lang]["script"], []).append(r1)

            # Save centroids for constellation: use unit-normalized active-mean centroids (smooth across all 13 layers)
            # plus check final projected head at L12
            if layer_i == 12:
                cent_for_pca = lens_pos_all.mean(dim=1).cpu().numpy().astype(np.float64)
            else:
                cent_for_pca = H_act_n.mean(axis=1).astype(np.float64)
            raw_centroids_per_layer.append(cent_for_pca)

            # Script-family clustering ratio: mean within-script centroid cosine vs between-script
            cent_u = cent_for_pca / np.maximum(np.linalg.norm(cent_for_pca, axis=1, keepdims=True), 1e-12)
            sim_mat = cent_u @ cent_u.T
            within_vals, between_vals = [], []
            for i in range(n_lang):
                for j in range(i + 1, n_lang):
                    if LANG_META[ALL_LANGS[i]]["script"] == LANG_META[ALL_LANGS[j]]["script"]:
                        within_vals.append(sim_mat[i, j])
                    else:
                        between_vals.append(sim_mat[i, j])
            script_separation = float(np.mean(within_vals) - np.mean(between_vals))

            # Cross-lingual same-image cosine (mean over all pairs vs EN)
            en_i = lang_to_idx["en"]
            en_align_act = float(np.mean([np.sum(H_act_n[li] * H_act_n[en_i], axis=1).mean() for li in range(n_lang) if li != en_i]))
            en_align_pos = float(np.mean([np.sum(H_pos_n[li] * H_pos_n[en_i], axis=1).mean() for li in range(n_lang) if li != en_i]))

        rec = {
            "layer": layer_i,
            "lang_probe_acc_active": round(lang_acc_act, 4),
            "lang_probe_acc_pos_last": round(lang_acc_pos, 4),
            "logit_lens_r1": round(float(np.mean(ll_r1)), 5),
            "logit_lens_cos": round(float(np.mean(ll_cos)), 5),
            "logit_lens_match_delta": round(float(np.mean(ll_match_delta)), 5),
            "logit_lens_pos_locales": int(sum(d > 0 for d in ll_match_delta)),
            "logit_lens_en_r1": round(float(ll_r1[lang_to_idx["en"]]), 5),
            "logit_lens_ja_r1": round(float(ll_r1[lang_to_idx["ja"]]), 5),
            "logit_lens_ja_match_delta": round(float(ll_match_delta[lang_to_idx["ja"]]), 5),
            "logit_lens_script_r1": {k: round(float(np.mean(v)), 5) for k, v in ll_script_r1.items()},
            "aligned_probe_r1": round(float(np.mean(al_r1)), 5),
            "aligned_probe_match_delta": round(float(np.mean(al_match_delta)), 5),
            "aligned_probe_pos_locales": int(sum(d > 0 for d in al_match_delta)),
            "aligned_probe_script_r1": {k: round(float(np.mean(v)), 5) for k, v in al_script_r1.items()},
            "var_active_img_pct": round(act_img_pct, 2),
            "var_active_lang_pct": round(act_lang_pct, 2),
            "var_active_int_pct": round(act_int_pct, 2),
            "var_pos_img_pct": round(pos_img_pct, 2),
            "var_pos_lang_pct": round(pos_lang_pct, 2),
            "en_align_active": round(en_align_act, 4),
            "en_align_pos_last": round(en_align_pos, 4),
            "script_separation": round(script_separation, 4),
            "pos_last_attn_to_active": round(float(attn_active_layers[:, layer_i - 1].mean()), 4) if layer_i > 0 else 0.0,
            "pos_last_attn_to_eos": round(float(attn_eos_layers[:, layer_i - 1].mean()), 4) if layer_i > 0 else 0.0,
        }
        text_layer_metrics.append(rec)
        print(
            f"[02] Text L{layer_i:02d} | LangProbe(act/pos)={lang_acc_act*100:5.1f}%/{lang_acc_pos*100:5.1f}% "
            f"| LogitLens R@1={rec['logit_lens_r1']*100:5.2f}% matchΔ={rec['logit_lens_match_delta']:+.4f} ({rec['logit_lens_pos_locales']}/36) "
            f"| Aligned R@1={rec['aligned_probe_r1']*100:5.2f}% | ImgVar={act_img_pct:4.1f}% LangVar={act_lang_pct:4.1f}% "
            f"| Attn->Act={rec['pos_last_attn_to_active']*100:4.1f}%",
            flush=True,
        )

    # 3. Procrustes-aligned smooth 2D + 3D Constellation Trajectories (L0 -> L12)
    # Anchor at L12 PCA, then align L11 -> L12, L10 -> L11, ... -> L0!
    constellation_layers: list[dict[str, Any]] = [{} for _ in range(13)]
    prev_coords_2d = None
    prev_coords_3d = None
    for layer_i in range(12, -1, -1):
        c2, evr2, _ = pca_project(raw_centroids_per_layer[layer_i], k=2)
        c3, evr3, _ = pca_project(raw_centroids_per_layer[layer_i], k=3)
        # Scale to unit RMS radius for clean visual comparison across layers
        c2 = c2 / max(math.sqrt(float(np.mean(np.sum(c2**2, axis=1)))), 1e-12)
        c3 = c3 / max(math.sqrt(float(np.mean(np.sum(c3**2, axis=1)))), 1e-12)
        if prev_coords_2d is not None:
            c2 = procrustes_align(c2, prev_coords_2d)
            c3 = procrustes_align(c3, prev_coords_3d)
        prev_coords_2d = c2
        prev_coords_3d = c3

        # Nearest neighbor edges in full 768-d centroid space (top-2 per language)
        C = raw_centroids_per_layer[layer_i]
        Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        S = Cn @ Cn.T
        np.fill_diagonal(S, -2.0)
        edges = []
        seen = set()
        for i in range(n_lang):
            top2 = np.argsort(-S[i])[:2]
            for j in top2:
                a, b = (int(i), int(j)) if i < j else (int(j), int(i))
                if (a, b) not in seen:
                    seen.add((a, b))
                    edges.append([a, b, round(float(S[a, b]), 3)])

        constellation_layers[layer_i] = {
            "layer": layer_i,
            "evr_2d": [round(float(x), 4) for x in evr2],
            "evr_3d": [round(float(x), 4) for x in evr3],
            "coords_2d": [[round(float(x), 4), round(float(y), 4)] for x, y in c2],
            "coords_3d": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in c3],
            "edges": edges,
        }

    # 4. Vision Transformer 13-Stage Logit Lens + 12-Head MAP Pooling Head Anatomy (360 images + Fairlady!)
    print("[02] Extracting Vision Transformer layers L0..L12 and 12-Head MAP Pooling weights...")
    v_pools_all = np.zeros((13, n_s, 768), dtype=np.float32)
    map_attn_all = np.zeros((n_s, 12, 256), dtype=np.float32)
    v_batch = 36
    for start in range(0, n_s, v_batch):
        end = min(start + v_batch, n_s)
        imgs = [load_rgb_image(rows[idx]["image/key"]) for idx in sample_idx[start:end]]
        inp = processor(images=imgs, return_tensors="pt").to(device)
        pools, mw = forward_vision_all_layers(model, inp["pixel_values"])
        for li in range(13):
            v_pools_all[li, start:end] = pools[li].cpu().numpy()
        map_attn_all[start:end] = mw.cpu().numpy()

    # Evaluate Vision Logit Lens against final first-caption text embeddings across all 36 languages
    # (Retrieve among the 360 sample images -> R@1 and cosine, plus Fairlady EN vs JA curve!)
    sample_text_gpu = torch.from_numpy(text_first[:, sample_idx, :]).to(device)  # [36, 360, 768]
    vision_layer_metrics: list[dict[str, Any]] = []
    # Also run Fairlady alone through Vision L0..L12
    fl_idx = image_ids.index(FAIRLADY_ID)
    fl_img = load_rgb_image(FAIRLADY_ID)
    fl_inp = processor(images=[fl_img], return_tensors="pt").to(device)
    fl_pools, fl_map_w = forward_vision_all_layers(model, fl_inp["pixel_values"])
    fl_caps_en = [c.lower() for c in rows[fl_idx]["en"]["caption"]]
    fl_caps_ja = [c.lower() for c in rows[fl_idx]["ja"]["caption"]]
    with torch.no_grad():
        t_fl_en = model.text_model(**processor(text=fl_caps_en, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)).pooler_output
        t_fl_en = t_fl_en / t_fl_en.norm(dim=-1, keepdim=True)
        t_fl_ja = model.text_model(**processor(text=fl_caps_ja, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)).pooler_output
        t_fl_ja = t_fl_ja / t_fl_ja.norm(dim=-1, keepdim=True)

    for layer_i in range(13):
        V_l = torch.from_numpy(v_pools_all[layer_i]).to(device)  # [360, 768]
        # Score each language's 360 captions against the 360 images at Vision Layer layer_i
        r1_list = []
        cos_list = []
        md_list = []
        script_r1: dict[str, list[float]] = {}
        diag_idx = torch.arange(n_s, device=device)
        for li, lang in enumerate(ALL_LANGS):
            S = sample_text_gpu[li] @ V_l.T  # [360, 360]
            gt = S.diagonal()
            ranks = (S > gt.unsqueeze(1)).sum(dim=1) + 1
            r1 = float((ranks == 1).float().mean().item())
            gt_np = gt.cpu().numpy()
            r1_list.append(r1)
            cos_list.append(float(gt_np.mean()))
            mm = sample_locales == lang
            md_list.append(float(gt_np[mm].mean() - gt_np[~mm].mean()))
            script_r1.setdefault(LANG_META[lang]["script"], []).append(r1)

        fl_v = fl_pools[layer_i]  # [1, 768]
        fl_en_cos = float((t_fl_en @ fl_v.T).mean().item())
        fl_ja_cos = float((t_fl_ja @ fl_v.T).mean().item())

        vision_layer_metrics.append({
            "layer": layer_i,
            "r1_360": round(float(np.mean(r1_list)), 5),
            "mean_cos": round(float(np.mean(cos_list)), 5),
            "match_delta": round(float(np.mean(md_list)), 5),
            "pos_locales": int(sum(d > 0 for d in md_list)),
            "script_r1": {k: round(float(np.mean(v)), 5) for k, v in script_r1.items()},
            "fairlady_en_cos": round(fl_en_cos, 5),
            "fairlady_ja_cos": round(fl_ja_cos, 5),
            "fairlady_ja_minus_en": round(fl_ja_cos - fl_en_cos, 5),
        })
        print(
            f"[02] Vision L{layer_i:02d} | R@1(360)={vision_layer_metrics[-1]['r1_360']*100:5.2f}% "
            f"| matchΔ={vision_layer_metrics[-1]['match_delta']:+.4f} ({vision_layer_metrics[-1]['pos_locales']}/36) "
            f"| Fairlady EN={fl_en_cos:.4f} JA={fl_ja_cos:.4f} (Δ={fl_ja_cos-fl_en_cos:+.4f})",
            flush=True,
        )

    # 5. 12-Head MAP Pooling Head Anatomy + Per-Language Gradient Importance on 36 images (1 per locale)
    print("[02] Profiling all 12 MAP Vision Pooling Heads (spatial maps, entropy, center-bias, per-language gradient importance)...")
    head_mean_maps = map_attn_all.mean(axis=0).reshape(12, 16, 16)  # [12, 16, 16]
    # Entropy per head across 256 patches (max entropy = ln(256) = 5.545)
    p = np.clip(map_attn_all, 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(axis=-1)  # [360, 12]
    # Center mask: inner 8x8 of 16x16 (25% area)
    gy, gx = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    center_mask = ((gy >= 4) & (gy < 12) & (gx >= 4) & (gx < 12)).ravel()
    border_mask = ((gy <= 1) | (gy >= 14) | (gx <= 1) | (gx >= 14)).ravel()
    center_mass = map_attn_all[:, :, center_mask].sum(axis=-1).mean(axis=0)  # [12]
    border_mass = map_attn_all[:, :, border_mask].sum(axis=-1).mean(axis=0)  # [12]
    top1_mass = map_attn_all.max(axis=-1).mean(axis=0)  # [12]

    # Compute exact per-head gradient importance for each of the 10 deep languages across 36 images (1/locale)!
    head_lang_imp = np.zeros((12, len(DEEP_LANGS)), dtype=np.float64)
    one_per_loc_idx = [sample_idx[i * 10] for i in range(n_lang)]
    head_mod = model.vision_model.head
    for img_i in one_per_loc_idx:
        im = load_rgb_image(rows[img_i]["image/key"])
        pv = processor(images=[im], return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            h_v = model.vision_model.post_layernorm(model.vision_model.encoder(model.vision_model.embeddings(pv)).last_hidden_state)
        h_v = h_v.detach()

        # Run MAP head with manual head split so we get exact per-head output gradient!
        # MultiheadAttention in_proj_weight: [3*768, 768], out_proj: [768, 768]
        # Clean way: hook or compute Q, K, V directly for exact 12-head decomposition!
        for dli, lang in enumerate(DEEP_LANGS):
            t_vec = torch.from_numpy(text_first[lang_to_idx[lang], img_i]).to(device)  # [768]
            t_vec = t_vec / t_vec.norm().clamp(min=1e-12)

            attn_m = head_mod.attention
            E = 768
            H = 12
            hd = E // H
            w_q, w_k, w_v = attn_m.in_proj_weight.chunk(3, dim=0)
            b_q, b_k, b_v = attn_m.in_proj_bias.chunk(3, dim=0)
            probe = head_mod.probe  # [1, 1, 768]
            Q = F.linear(probe, w_q, b_q).view(1, 1, H, hd).transpose(1, 2)  # [1, 12, 1, 64]
            K = F.linear(h_v, w_k, b_k).view(1, 256, H, hd).transpose(1, 2)  # [1, 12, 256, 64]
            V = F.linear(h_v, w_v, b_v).view(1, 256, H, hd).transpose(1, 2)  # [1, 12, 256, 64]
            scores = (Q @ K.transpose(-2, -1)) / math.sqrt(hd)  # [1, 12, 1, 256]
            w_attn = scores.softmax(dim=-1)
            head_ctx = (w_attn @ V).squeeze(2)  # [1, 12, 64]
            head_ctx.retain_grad()
            concat = head_ctx.reshape(1, 1, E)
            out_a = attn_m.out_proj(concat)
            out_pool = (out_a + head_mod.mlp(head_mod.layernorm(out_a)))[:, 0, :]
            out_pool_n = out_pool / out_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            cos = (out_pool_n * t_vec.unsqueeze(0)).sum()
            model.zero_grad(set_to_none=True)
            cos.backward()
            # Head contribution magnitude = |(grad * act).sum(-1)|
            imp = (head_ctx.grad * head_ctx).sum(dim=-1).abs().squeeze(0).detach().cpu().numpy()  # [12]
            head_lang_imp[:, dli] += imp / len(one_per_loc_idx)

    # Also store Fairlady's 12 individual MAP head attention maps!
    fl_head_maps = fl_map_w[0].cpu().numpy().reshape(12, 16, 16)

    map_heads_summary = []
    for h_i in range(12):
        # Classify behavioral role from measured stats
        e_norm = float(ent[:, h_i].mean() / math.log(256.0))
        cm = float(center_mass[h_i])
        bm = float(border_mass[h_i])
        if cm >= 0.42:
            role = "Foreground Focus"
        elif bm >= 0.48:
            role = "Border / Context"
        elif e_norm <= 0.55:
            role = "Sparse Salient Anchor"
        else:
            role = "Distributed Scene Gist"
        map_heads_summary.append({
            "head": h_i,
            "role": role,
            "mean_entropy_norm": round(e_norm, 4),
            "center_mass_25pct": round(cm, 4),
            "border_mass_44pct": round(bm, 4),
            "top1_patch_mass": round(float(top1_mass[h_i]), 4),
            "mean_map_16x16": [[round(float(v), 5) for v in row] for row in head_mean_maps[h_i]],
            "fairlady_map_16x16": [[round(float(v), 5) for v in row] for row in fl_head_maps[h_i]],
            "lang_grad_importance": {
                DEEP_LANGS[dli]: round(float(head_lang_imp[h_i, dli]), 5)
                for dli in range(len(DEEP_LANGS))
            },
        })

    out_json = {
        "sample_size": n_s,
        "train_size": int(train_mask.sum()),
        "test_size": int(test_mask.sum()),
        "languages": ALL_LANGS,
        "deep_languages": DEEP_LANGS,
        "text_layers": text_layer_metrics,
        "vision_layers": vision_layer_metrics,
        "constellation_layers": constellation_layers,
        "map_heads": map_heads_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(RESULTS_DIR / "layer_trajectory.json", out_json)
    print(f"[02] Done in {time.time() - t0:.1f}s! Saved layer_trajectory.json.")


if __name__ == "__main__":
    main()
