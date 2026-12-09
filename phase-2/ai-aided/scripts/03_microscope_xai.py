"""Pillar 3: 48-Image x 10-Language Cross-Modal Mechanistic Microscope.
Computes 4 visual XAI methods at native 16x16 ViT resolution (Latent Patch IG,
Chefer-MAP Transformer Attention Relevancy, Pixel IG with <0.002 completeness,
and Grid LIME with 2nd-seed stability & held-out R^2), full Deletion & Insertion
faithfulness curves (Gray & Blur vs Random), Text-Side Token Attribution (LOTO +
Grad*Input), Spotlight Token<->Patch Grounding Maps, and Top-5 Visual Confusers.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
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
    gaussian_blur_tensor,
    load_attributions,
    load_model_and_processor,
    load_rgb_image,
    load_xm3600,
    save_json,
    spearmanr_np,
)

FRACS = [0.0, 8 / 256, 16 / 256, 32 / 256, 48 / 256, 64 / 256, 96 / 256]  # 0%, 3.1%, 6.25%, 12.5%, 18.75%, 25%, 37.5%
K_PATCHES = [0, 8, 16, 32, 48, 64, 96]
METHODS = ["latent_ig", "chefer_map", "pixel_ig", "grid_lime"]


def gauss_legendre_01(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    alphas = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    return alphas.astype(np.float32), w.astype(np.float32)


def compute_latent_patch_ig(
    model, h_ln: torch.Tensor, text_vecs: torch.Tensor, n_steps: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gauss-Legendre IG on internal ViT post_layernorm patches [1, 256, 768] -> MAP head.
    text_vecs: [L, 768] unit-normalized. Returns maps [L, 16, 16] and abs completeness residuals [L].
    """
    device = h_ln.device
    head = model.vision_model.head
    alphas, weights = gauss_legendre_01(n_steps)
    alphas_t = torch.from_numpy(alphas).to(device).view(n_steps, 1, 1)
    weights_t = torch.from_numpy(weights).to(device).view(n_steps, 1, 1)

    h_base = torch.zeros_like(h_ln)
    # Endpoints for completeness check
    with torch.no_grad():
        v_full = head(h_ln)
        v_full = v_full / v_full.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        v_zero = head(h_base)
        v_zero = v_zero / v_zero.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        target_diff = ((v_full - v_zero) @ text_vecs.T).squeeze(0).cpu().numpy()  # [L]

    L = text_vecs.shape[0]
    maps = np.zeros((L, 16, 16), dtype=np.float32)
    residuals = np.zeros(L, dtype=np.float32)

    # Interpolated latent states [n_steps, 256, 768]
    h_interp = (alphas_t * h_ln).detach().requires_grad_(True)
    v_out = head(h_interp)  # [n_steps, 768]
    v_out = v_out / v_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    scores = v_out @ text_vecs.T  # [n_steps, L]

    for li in range(L):
        grad = torch.autograd.grad(
            scores[:, li].sum(), h_interp, retain_graph=(li < L - 1)
        )[0]  # [n_steps, 256, 768]
        # Weighted integral * (h_ln - 0)
        ig = ((grad * weights_t).sum(dim=0) * h_ln.squeeze(0)).sum(dim=-1)  # [256]
        ig_np = ig.detach().cpu().numpy().astype(np.float32)
        maps[li] = ig_np.reshape(16, 16)
        residuals[li] = abs(float(ig_np.sum()) - float(target_diff[li]))

    return maps, residuals


def compute_chefer_map_relevancy(
    model, pixel_values: torch.Tensor, text_vecs: torch.Tensor
) -> np.ndarray:
    """Exact Chefer et al. gradient-weighted attention relevancy across all 12 ViT layers + 12-head MAP head.
    Returns [L, 16, 16] nonnegative attention routing maps.
    """
    device = pixel_values.device
    L = text_vecs.shape[0]
    maps = np.zeros((L, 16, 16), dtype=np.float32)

    h = model.vision_model.embeddings(pixel_values)
    layer_attns: list[torch.Tensor] = []
    for layer in model.vision_model.encoder.layers:
        res = h
        ln1 = layer.layer_norm1(h)
        attn_out, attn_w = layer.self_attn(hidden_states=ln1, attention_mask=None)
        attn_w.retain_grad()
        layer_attns.append(attn_w)
        h = res + attn_out
        h = h + layer.mlp(layer.layer_norm2(h))

    h_ln = model.vision_model.post_layernorm(h)
    head = model.vision_model.head
    attn_m = head.attention
    E, H, hd = 768, 12, 64
    w_q, w_k, w_v = attn_m.in_proj_weight.chunk(3, dim=0)
    b_q, b_k, b_v = attn_m.in_proj_bias.chunk(3, dim=0)
    probe = head.probe.repeat(1, 1, 1)
    Q = F.linear(probe, w_q, b_q).view(1, 1, H, hd).transpose(1, 2)
    K = F.linear(h_ln, w_k, b_k).view(1, 256, H, hd).transpose(1, 2)
    V = F.linear(h_ln, w_v, b_v).view(1, 256, H, hd).transpose(1, 2)
    map_attn_w = ((Q @ K.transpose(-2, -1)) / math.sqrt(hd)).softmax(dim=-1)  # [1, 12, 1, 256]
    map_attn_w.retain_grad()
    ctx = (map_attn_w @ V).transpose(1, 2).reshape(1, 1, E)
    out_a = attn_m.out_proj(ctx)
    v_pool = (out_a + head.mlp(head.layernorm(out_a)))[:, 0, :]
    v_pool = v_pool / v_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    scores = (v_pool @ text_vecs.T).squeeze(0)  # [L]

    eye = torch.eye(256, device=device, dtype=torch.float32)
    for li in range(L):
        model.zero_grad(set_to_none=True)
        for a in layer_attns:
            a.grad = None
        map_attn_w.grad = None
        scores[li].backward(retain_graph=(li < L - 1))

        R = eye.clone()
        for a in layer_attns:
            cam = (a.grad[0] * a[0]).clamp(min=0.0).mean(dim=0)  # [256, 256]
            R = R + cam @ R
        # Contract with gradient-weighted MAP probe attention
        map_cam = (map_attn_w.grad[0] * map_attn_w[0]).clamp(min=0.0).mean(dim=0)  # [1, 256]
        rel = (map_cam @ R).squeeze(0)  # [256]
        maps[li] = rel.detach().cpu().numpy().reshape(16, 16).astype(np.float32)

    return maps


def compute_pixel_ig(
    model,
    pixel_values: torch.Tensor,
    baseline: torch.Tensor,
    text_vecs: torch.Tensor,
    tol: float = 0.002,
    steps_seq: tuple[int, ...] = (64, 128, 256, 512, 1024, 2048),
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Exact Gauss-Legendre pixel IG aggregated to 16x16 ViT patches, refining per target until |res| <= tol."""
    device = pixel_values.device
    L = text_vecs.shape[0]
    diff_img = pixel_values - baseline  # [1, 3, 256, 256]

    with torch.no_grad():
        v_x = model.vision_model(pixel_values=pixel_values).pooler_output
        v_x = v_x / v_x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        v_b = model.vision_model(pixel_values=baseline).pooler_output
        v_b = v_b / v_b.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        target_diff = ((v_x - v_b) @ text_vecs.T).squeeze(0).cpu().numpy()  # [L]

    maps = np.zeros((L, 16, 16), dtype=np.float32)
    residuals = np.full(L, 999.0, dtype=np.float32)
    steps_used = [0] * L
    remaining = list(range(L))

    chunk_size = 32  # 32 images at 256x256 fits trivially in 32GB VRAM with autograd!
    for n_steps in steps_seq:
        if not remaining:
            break
        alphas, weights = gauss_legendre_01(n_steps)
        rem_t = text_vecs[remaining]  # [R, 768]
        R = len(remaining)
        acc_grads = torch.zeros((R, 3, 256, 256), device=device, dtype=torch.float32)

        for start in range(0, n_steps, chunk_size):
            end = min(start + chunk_size, n_steps)
            a_c = torch.from_numpy(alphas[start:end]).to(device).view(-1, 1, 1, 1)
            w_c = torch.from_numpy(weights[start:end]).to(device).view(-1, 1, 1, 1)
            inp = (baseline + a_c * diff_img).detach().requires_grad_(True)
            v_out = model.vision_model(pixel_values=inp).pooler_output
            v_out = v_out / v_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            scores = v_out @ rem_t.T  # [C, R]
            for ri in range(R):
                g = torch.autograd.grad(
                    scores[:, ri].sum(), inp, retain_graph=(ri < R - 1)
                )[0]
                acc_grads[ri] += (g * w_c).sum(dim=0).detach()

        next_remaining = []
        for ri, li in enumerate(remaining):
            pixel_attr = (acc_grads[ri] * diff_img.squeeze(0)).sum(dim=0)  # [256, 256]
            # Exact sum into 16x16 native ViT patches (each patch = 16x16 pixels)
            patch_attr = pixel_attr.view(16, 16, 16, 16).sum(dim=(1, 3)).cpu().numpy().astype(np.float32)
            res = abs(float(patch_attr.sum()) - float(target_diff[li]))
            maps[li] = patch_attr
            residuals[li] = res
            steps_used[li] = n_steps
            if res > tol:
                next_remaining.append(li)
        remaining = next_remaining

    return maps, residuals, steps_used


@torch.no_grad()
def compute_grid_lime_multi(
    model,
    pixel_values: torch.Tensor,
    text_vecs: torch.Tensor,
    seed_base: int,
    n_train: int = 512,
    n_val: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact regular 8x8 Grid LIME (upsampled to 16x16) across all L languages in one GPU image pass.
    Returns (maps_16x16 [L, 16, 16], seed_corr [L], holdout_r2 [L]).
    """
    device = pixel_values.device
    L = text_vecs.shape[0]
    G = 8
    P = G * G  # 64

    def sample_masks(seed: int, n: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        # Varied keep probabilities for rich local/mid perturbation coverage
        probs = rng.uniform(0.35, 0.90, size=(n, 1))
        m = (rng.random((n, P)) < probs).astype(np.float32)
        # Ensure no all-zero mask
        zero_rows = m.sum(axis=1) == 0
        m[zero_rows, 0] = 1.0
        return m

    m_s1 = sample_masks(seed_base, n_train)
    m_s2 = sample_masks(seed_base + 10007, n_train)
    m_val = sample_masks(seed_base + 20011, n_val)
    all_masks = np.vstack([m_s1, m_s2, m_val])  # [N_tot, 64]
    n_tot = all_masks.shape[0]

    # Encode all masked images in batches of 128 on RTX 5090!
    feats_all = np.zeros((n_tot, 768), dtype=np.float32)
    bs = 128
    for start in range(0, n_tot, bs):
        end = min(start + bs, n_tot)
        m_b = torch.from_numpy(all_masks[start:end]).to(device).view(-1, 1, G, G)
        m_up = F.interpolate(m_b, size=(256, 256), mode="nearest")
        # Gray baseline in SigLIP normalized space is 0.0!
        x_masked = pixel_values * m_up
        v = model.vision_model(pixel_values=x_masked).pooler_output
        v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        feats_all[start:end] = v.cpu().numpy()

    # Exact cosine scores for all L languages at once: [N_tot, L]
    t_np = text_vecs.detach().cpu().numpy().astype(np.float32)
    y_all = feats_all @ t_np.T  # [N_tot, L]
    y_s1 = y_all[:n_train]
    y_s2 = y_all[n_train : 2 * n_train]
    y_val = y_all[2 * n_train :]

    def fit_weighted_ridge(M: np.ndarray, Y: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        # Cosine distance to all-ones vector
        ones = np.ones((1, P), dtype=np.float64)
        M64 = M.astype(np.float64)
        cos_sim = (M64 @ ones.T).ravel() / (np.linalg.norm(M64, axis=1) * math.sqrt(P))
        dist = 1.0 - cos_sim
        w = np.exp(-(dist**2) / (0.25**2))  # kernel width 0.25
        X = np.hstack([M64, np.ones((M.shape[0], 1), dtype=np.float64)])  # [N, 65]
        XtW = X.T * w[None, :]
        reg = np.eye(P + 1, dtype=np.float64) * lam
        reg[-1, -1] = 0.0
        coef = np.linalg.solve(XtW @ X + reg, XtW @ Y.astype(np.float64))  # [65, L]
        return coef[:P].T, coef[P]  # [L, 64], [L]

    coef1, b1 = fit_weighted_ridge(m_s1, y_s1)
    coef2, _ = fit_weighted_ridge(m_s2, y_s2)

    # Held-out R^2 on m_val
    preds_val = m_val.astype(np.float64) @ coef1.T + b1[None, :]  # [n_val, L]
    ss_res = np.sum((y_val.astype(np.float64) - preds_val) ** 2, axis=0)
    ss_tot = np.sum((y_val.astype(np.float64) - y_val.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    seed_corr = np.array([spearmanr_np(coef1[li], coef2[li]) for li in range(L)], dtype=np.float32)
    # Upsample 8x8 -> 16x16 (each 8x8 supercell covers 2x2 ViT patches, divided by 4 to preserve sum scale)
    maps_16 = np.repeat(np.repeat(coef1.reshape(L, G, G), 2, axis=1), 2, axis=2) / 4.0
    return maps_16.astype(np.float32), seed_corr, r2.astype(np.float32)


@torch.no_grad()
def compute_faithfulness_curves(
    model,
    pixel_values: torch.Tensor,
    blur_values: torch.Tensor,
    text_vecs: torch.Tensor,
    method_maps: dict[str, np.ndarray],
    seed_base: int,
    n_random: int = 12,
) -> dict[str, Any]:
    """Compute progressive Deletion & Insertion curves (Gray & Blur) across all 4 methods + Random."""
    device = pixel_values.device
    L = text_vecs.shape[0]
    n_steps = len(K_PATCHES)  # 7 (including 0)

    # Base score (k=0 deletion = full image; k=0 insertion = fully masked baseline)
    v_full = model.vision_model(pixel_values=pixel_values).pooler_output
    v_full = v_full / v_full.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    s_full = (v_full @ text_vecs.T).squeeze(0).cpu().numpy()  # [L]

    v_gray0 = model.vision_model(pixel_values=torch.zeros_like(pixel_values)).pooler_output
    v_gray0 = v_gray0 / v_gray0.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    s_gray0 = (v_gray0 @ text_vecs.T).squeeze(0).cpu().numpy()

    v_blur0 = model.vision_model(pixel_values=blur_values).pooler_output
    v_blur0 = v_blur0 / v_blur0.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    s_blur0 = (v_blur0 @ text_vecs.T).squeeze(0).cpu().numpy()

    # Build all unique 16x16 binary KEEP masks to evaluate in one clean GPU batch
    # Each entry: keep_mask [256] float32 (1=keep original, 0=replace with fill)
    mask_list: list[np.ndarray] = []
    # Map (mode, method, lang, step_idx) -> index in mask_list
    lookup: dict[tuple[str, str, int, int], int] = {}

    for m_name in METHODS:
        maps = method_maps[m_name]  # [L, 16, 16]
        for li in range(L):
            order = np.argsort(-maps[li].ravel(), kind="mergesort")
            for si, k in enumerate(K_PATCHES):
                if k == 0:
                    continue
                top_idx = order[:k]
                # Deletion mask: remove top k
                del_m = np.ones(256, dtype=np.float32)
                del_m[top_idx] = 0.0
                lookup[("del", m_name, li, si)] = len(mask_list)
                mask_list.append(del_m)
                # Insertion mask: keep ONLY top k
                ins_m = np.zeros(256, dtype=np.float32)
                ins_m[top_idx] = 1.0
                lookup[("ins", m_name, li, si)] = len(mask_list)
                mask_list.append(ins_m)

    # Random baseline masks (shared across languages per step!)
    rng = np.random.default_rng(seed_base + 777)
    rand_lookup: dict[tuple[str, int], list[int]] = {}
    for si, k in enumerate(K_PATCHES):
        if k == 0:
            continue
        del_ids, ins_ids = [], []
        for _ in range(n_random):
            chosen = rng.choice(256, size=k, replace=False)
            dm = np.ones(256, dtype=np.float32)
            dm[chosen] = 0.0
            del_ids.append(len(mask_list))
            mask_list.append(dm)
            im = np.zeros(256, dtype=np.float32)
            im[chosen] = 1.0
            ins_ids.append(len(mask_list))
            mask_list.append(im)
        rand_lookup[("del", si)] = del_ids
        rand_lookup[("ins", si)] = ins_ids

    masks_np = np.stack(mask_list, axis=0)  # [N_m, 256]
    n_m = masks_np.shape[0]
    t_np = text_vecs.detach().cpu().numpy().astype(np.float32)

    out_scores: dict[str, np.ndarray] = {}
    for fill_name, fill_tensor in [("gray", torch.zeros_like(pixel_values)), ("blur", blur_values)]:
        feats = np.zeros((n_m, 768), dtype=np.float32)
        bs = 128
        for start in range(0, n_m, bs):
            end = min(start + bs, n_m)
            mb = torch.from_numpy(masks_np[start:end]).to(device).view(-1, 1, 16, 16)
            mup = F.interpolate(mb, size=(256, 256), mode="nearest")
            x = pixel_values * mup + fill_tensor * (1.0 - mup)
            v = model.vision_model(pixel_values=x).pooler_output
            v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            feats[start:end] = v.cpu().numpy()
        out_scores[fill_name] = feats @ t_np.T  # [N_m, L]

    # Assemble clean curves [L, n_steps] for every (fill, mode, method)
    curves: dict[str, Any] = {}
    for fill_name in ("gray", "blur"):
        S = out_scores[fill_name]
        s0_ins = s_gray0 if fill_name == "gray" else s_blur0
        curves[fill_name] = {"del": {}, "ins": {}}
        for m_name in METHODS:
            c_del = np.zeros((L, n_steps), dtype=np.float32)
            c_ins = np.zeros((L, n_steps), dtype=np.float32)
            c_del[:, 0] = s_full
            c_ins[:, 0] = s0_ins
            for li in range(L):
                for si in range(1, n_steps):
                    c_del[li, si] = S[lookup[("del", m_name, li, si)], li]
                    c_ins[li, si] = S[lookup[("ins", m_name, li, si)], li]
            curves[fill_name]["del"][m_name] = c_del
            curves[fill_name]["ins"][m_name] = c_ins

        # Random curves [L, n_steps]
        r_del = np.zeros((L, n_steps), dtype=np.float32)
        r_ins = np.zeros((L, n_steps), dtype=np.float32)
        r_del[:, 0] = s_full
        r_ins[:, 0] = s0_ins
        for si in range(1, n_steps):
            r_del[:, si] = S[rand_lookup[("del", si)]].mean(axis=0)
            r_ins[:, si] = S[rand_lookup[("ins", si)]].mean(axis=0)
        curves[fill_name]["del"]["random"] = r_del
        curves[fill_name]["ins"]["random"] = r_ins

    return curves


def compute_text_token_attribution(
    model,
    processor,
    caption: str,
    img_vec: torch.Tensor,
    device: str,
) -> list[dict[str, Any]]:
    """Exact Leave-One-Token-Out (LOTO) occlusion + Embedding Grad*Input per active token."""
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    cap_low = caption.lower()
    ids = tok(cap_low, padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].to(device)  # [1, 64]
    ids_list = ids[0].tolist()
    active_pos = [i for i, tid in enumerate(ids_list) if tid != pad_id and tid != eos_id]
    if not active_pos:
        return []

    raw_toks = tok.convert_ids_to_tokens([ids_list[i] for i in active_pos])

    # 1. Exact LOTO occlusion (remove token at pos i, shift left, pad end — batched!)
    batch_ids = [ids_list]
    for p in active_pos:
        mod = ids_list[:p] + ids_list[p + 1 :] + [pad_id]
        batch_ids.append(mod)
    batch_t = torch.tensor(batch_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        t_out = model.text_model(input_ids=batch_t).pooler_output
        t_out = t_out / t_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        sims = (t_out @ img_vec.unsqueeze(1)).squeeze(1).cpu().numpy()  # [1 + T]
    base_sim = float(sims[0])
    loto_deltas = [base_sim - float(sims[1 + k]) for k in range(len(active_pos))]

    # 2. Embedding Grad * Input (exact first-order white-box token attribution)
    emb_layer = model.text_model.embeddings
    tok_embs = emb_layer.token_embedding(ids).detach().requires_grad_(True)
    pos_ids = torch.arange(64, device=device).unsqueeze(0)
    h = tok_embs + emb_layer.position_embedding(pos_ids)
    for layer in model.text_model.encoder.layers:
        h = layer(h, attention_mask=None)
    t_pool = model.text_model.head(model.text_model.final_layer_norm(h)[:, -1, :])
    t_pool = t_pool / t_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    score = (t_pool * img_vec.unsqueeze(0)).sum()
    grad_e = torch.autograd.grad(score, tok_embs)[0]  # [1, 64, 768]
    gi = (grad_e * tok_embs).sum(dim=-1)[0].detach().cpu().numpy()

    out = []
    for k, p in enumerate(active_pos):
        piece = raw_toks[k]
        disp = piece.replace("▁", " ")
        out.append({
            "pos": int(p),
            "token_id": int(ids_list[p]),
            "raw": piece,
            "display": disp,
            "loto": round(float(loto_deltas[k]), 5),
            "grad_input": round(float(gi[p]), 5),
        })
    return out


def compute_token_patch_grounding(
    model,
    processor,
    h_ln: torch.Tensor,
    caption: str,
    device: str,
) -> list[dict[str, Any]]:
    """For spotlight cases: exact 16x16 visual patch delta Map(full) - Map(without token k)."""
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    cap_low = caption.lower()
    ids_list = tok(cap_low, padding="max_length", max_length=64, truncation=True)["input_ids"]
    active_pos = [i for i, tid in enumerate(ids_list) if tid != pad_id and tid != eos_id]
    if not active_pos:
        return []
    # Cap to first 24 tokens if extraordinarily long so JSON stays sleek
    active_pos = active_pos[:24]
    raw_toks = tok.convert_ids_to_tokens([ids_list[i] for i in active_pos])

    batch_ids = [ids_list]
    for p in active_pos:
        batch_ids.append(ids_list[:p] + ids_list[p + 1 :] + [pad_id])
    batch_t = torch.tensor(batch_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        t_out = model.text_model(input_ids=batch_t).pooler_output
        t_out = t_out / t_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)  # [1+T, 768]

    maps, _ = compute_latent_patch_ig(model, h_ln, t_out, n_steps=24)  # [1+T, 16, 16]
    full_map = maps[0]
    groundings = []
    for k, p in enumerate(active_pos):
        delta_map = full_map - maps[1 + k]  # [16, 16]: patches driven positively by token k!
        groundings.append({
            "pos": int(p),
            "raw": raw_toks[k],
            "display": raw_toks[k].replace("▁", " "),
            "delta_map_16x16": [[round(float(v), 5) for v in row] for row in delta_map],
            "delta_sum": round(float(delta_map.sum()), 5),
        })
    return groundings


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_xm3600()
    attributions = load_attributions()
    cohort = json.load((RESULTS_DIR / "cohort.json").open())
    gallery_v = np.load(RESULTS_DIR / "gallery_image_features.npy")  # [3600, 768]
    gallery_v_gpu = torch.from_numpy(gallery_v).to(device)
    text_first = np.load(RESULTS_DIR / "text_first_features.npy").astype(np.float32)  # [36, 3600, 768]
    scores_npz = np.load(RESULTS_DIR / "full_scores_3600x36.npz")
    first_cos = scores_npz["first_cos"]    # [36, 3600]
    first_rank = scores_npz["first_rank"]  # [36, 3600]
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    cases_dir = RESULTS_DIR / "microscope_cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    model, processor = load_model_and_processor(device=device, eager=True)

    # Blur-baseline IG sensitivity check on Fairlady + first 5 random images
    rand_list = [c["image_id"] for c in cohort if c["group"] == "random_36"]
    blur_sens_ids = {FAIRLADY_ID} | set(rand_list[:5])

    print(f"[03] Running 4-method visual XAI + token attribution + faithfulness curves for {len(cohort)} images x {len(DEEP_LANGS)} languages = {len(cohort)*len(DEEP_LANGS)} targets...")

    for ci, item in enumerate(cohort):
        img_id = item["image_id"]
        img_idx = item["image_idx"]
        case_path = cases_dir / f"case_{img_id}.json"
        if case_path.exists():
            print(f"[03] [{ci+1:2d}/{len(cohort)}] Cached {img_id} ({item['locale']})")
            continue

        tc = time.time()
        img = load_rgb_image(img_id)
        pv = processor(images=[img], return_tensors="pt")["pixel_values"].to(device)  # [1, 3, 256, 256]
        gray_base = torch.zeros_like(pv)
        blur_base = gaussian_blur_tensor(pv, sigma=14.0, kernel_size=31)

        with torch.no_grad():
            v_enc = model.vision_model.encoder(model.vision_model.embeddings(pv)).last_hidden_state
            h_ln = model.vision_model.post_layernorm(v_enc)  # [1, 256, 768]
            v_pool = model.vision_model.head(h_ln)
            v_pool = v_pool / v_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        img_vec = v_pool.squeeze(0)  # [768]

        # Deep 10 language text vectors [10, 768]
        deep_t = torch.from_numpy(
            np.stack([text_first[lang_to_idx[l], img_idx] for l in DEEP_LANGS], axis=0)
        ).to(device)
        deep_t = deep_t / deep_t.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        # 1. Method A: Latent Patch IG (16x16)
        latent_maps, latent_res = compute_latent_patch_ig(model, h_ln, deep_t, n_steps=32)

        # 2. Method B: Chefer-MAP Transformer Attention Relevancy (16x16)
        chefer_maps = compute_chefer_map_relevancy(model, pv, deep_t)

        # 3. Method C: Pixel IG (16x16, strict <0.002 completeness)
        pixel_maps, pixel_res, pixel_steps = compute_pixel_ig(model, pv, gray_base, deep_t, tol=0.002)

        # Optional Blur-baseline IG sensitivity check on 6 prespecified images
        blur_ig_corr = None
        if img_id in blur_sens_ids:
            blur_maps, blur_res, _ = compute_pixel_ig(model, pv, blur_base, deep_t, tol=0.002)
            blur_ig_corr = {
                DEEP_LANGS[li]: round(spearmanr_np(pixel_maps[li], blur_maps[li]), 4)
                for li in range(len(DEEP_LANGS))
            }

        # 4. Method D: Grid LIME (8x8 -> 16x16, with 2nd-seed stability & held-out R^2)
        lime_maps, lime_seed_corr, lime_r2 = compute_grid_lime_multi(
            model, pv, deep_t, seed_base=SEED + img_idx * 31
        )

        method_maps = {
            "latent_ig": latent_maps,
            "chefer_map": chefer_maps,
            "pixel_ig": pixel_maps,
            "grid_lime": lime_maps,
        }

        # 5. Progressive Deletion & Insertion Faithfulness Curves (Gray & Blur vs Random)
        curves = compute_faithfulness_curves(
            model, pv, blur_base, deep_t, method_maps, seed_base=SEED + img_idx * 97
        )

        # 6. Method x Method Spearman Agreement for each language + Language x Language Agreement per method
        method_agreement: dict[str, dict[str, float]] = {}
        for li, lang in enumerate(DEEP_LANGS):
            pairs = {}
            for a_i in range(len(METHODS)):
                for b_i in range(a_i + 1, len(METHODS)):
                    ma, mb = METHODS[a_i], METHODS[b_i]
                    pairs[f"{ma}__{mb}"] = round(spearmanr_np(method_maps[ma][li], method_maps[mb][li]), 4)
            method_agreement[lang] = pairs

        # 7. Text-Side Token Attribution for all 10 deep languages
        token_attrs: dict[str, list[dict[str, Any]]] = {}
        for li, lang in enumerate(DEEP_LANGS):
            cap = rows[img_idx][lang]["caption"][0]
            token_attrs[lang] = compute_text_token_attribution(model, processor, cap, img_vec, device)

        # 8. Cross-Modal Token <-> Patch Grounding for Spotlight 12 cases (focus langs + en + ja)
        token_grounding: dict[str, list[dict[str, Any]]] = {}
        if item["group"] == "spotlight_12":
            g_langs = list(dict.fromkeys(item.get("focus_langs", []) + ["en", "ja"]))
            for lang in g_langs:
                cap = rows[img_idx][lang]["caption"][0]
                token_grounding[lang] = compute_token_patch_grounding(model, processor, h_ln, cap, device)

        # 9. Top-5 Retrieved Gallery Visual Confusers for all 10 deep languages
        top5_neighbors: dict[str, list[dict[str, Any]]] = {}
        with torch.no_grad():
            all_scores = (deep_t @ gallery_v_gpu.T).cpu().numpy()  # [10, 3600]
        for li, lang in enumerate(DEEP_LANGS):
            s_row = all_scores[li]
            top5_idx = np.argsort(-s_row, kind="mergesort")[:5]
            neigh = []
            for rk, ni in enumerate(top5_idx, start=1):
                ni = int(ni)
                neigh.append({
                    "rank": rk,
                    "image_idx": ni,
                    "image_id": rows[ni]["image/key"],
                    "locale": rows[ni]["image/locale"],
                    "is_target": ni == img_idx,
                    "cosine": round(float(s_row[ni]), 5),
                    "en_caption": rows[ni]["en"]["caption"][0],
                })
            top5_neighbors[lang] = neigh

        # 10. All 36 languages overview for this image
        all36 = []
        for l_i, lang in enumerate(ALL_LANGS):
            all36.append({
                "code": lang,
                "caption": rows[img_idx][lang]["caption"][0],
                "all_captions": rows[img_idx][lang]["caption"],
                "cosine": round(float(first_cos[l_i, img_idx]), 5),
                "rank": int(first_rank[l_i, img_idx]),
            })

        # Serialize compactly
        deep_payload: dict[str, Any] = {}
        for li, lang in enumerate(DEEP_LANGS):
            l_i = lang_to_idx[lang]
            deep_payload[lang] = {
                "caption": rows[img_idx][lang]["caption"][0],
                "cosine": round(float(first_cos[l_i, img_idx]), 5),
                "rank": int(first_rank[l_i, img_idx]),
                "maps": {
                    m: [[round(float(v), 5) for v in row] for row in method_maps[m][li]]
                    for m in METHODS
                },
                "quality": {
                    "latent_ig_res": round(float(latent_res[li]), 6),
                    "pixel_ig_res": round(float(pixel_res[li]), 6),
                    "pixel_ig_steps": int(pixel_steps[li]),
                    "lime_r2": round(float(lime_r2[li]), 4),
                    "lime_seed_rho": round(float(lime_seed_corr[li]), 4),
                },
                "curves": {
                    fill: {
                        mode: {
                            m: [round(float(v), 5) for v in curves[fill][mode][m][li]]
                            for m in METHODS + ["random"]
                        }
                        for mode in ("del", "ins")
                    }
                    for fill in ("gray", "blur")
                },
                "method_agreement": method_agreement[lang],
                "tokens": token_attrs[lang],
                "top5": top5_neighbors[lang],
            }

        case_obj = {
            **item,
            "attribution": attributions.get(img_id, {"author": "Unknown", "license": "", "url": ""}),
            "all36": all36,
            "deep": deep_payload,
            "token_grounding": token_grounding,
            "blur_ig_corr": blur_ig_corr,
            "elapsed_sec": round(time.time() - tc, 2),
        }
        save_json(case_path, case_obj)

        max_res = float(pixel_res.max())
        med_r2 = float(np.median(lime_r2))
        print(
            f"[03] [{ci+1:2d}/{len(cohort)}] {img_id} ({item['locale']:>3s}, {item['group']:<12s}) "
            f"| max_IG_res={max_res:.5f} (maxSteps={max(pixel_steps):4d}) | med_LIME_R2={med_r2:.3f} "
            f"| {time.time()-tc:.2f}s",
            flush=True,
        )

    # Aggregate unbiased Random-36 summary across all 360 random targets!
    print("[03] Aggregating unbiased Random-36 faithfulness, agreement & quality summaries...")
    rand_cases = [
        json.load((cases_dir / f"case_{c['image_id']}.json").open())
        for c in cohort
        if c["group"] == "random_36"
    ]
    n_r = len(rand_cases)
    n_dl = len(DEEP_LANGS)

    # Pooled & per-language curves
    agg_curves: dict[str, Any] = {}
    for fill in ("gray", "blur"):
        agg_curves[fill] = {}
        for mode in ("del", "ins"):
            agg_curves[fill][mode] = {"all": {}, "by_lang": {}}
            for m in METHODS + ["random"]:
                arr = np.array(
                    [[c["deep"][l]["curves"][fill][mode][m] for l in DEEP_LANGS] for c in rand_cases],
                    dtype=np.float64,
                )  # [36, 10, 7]
                agg_curves[fill][mode]["all"][m] = [round(float(x), 5) for x in arr.mean(axis=(0, 1))]
                agg_curves[fill][mode]["by_lang"][m] = {
                    l: [round(float(x), 5) for x in arr[:, li, :].mean(axis=0)]
                    for li, l in enumerate(DEEP_LANGS)
                }

    # Compute exact trapezoidal AOC (Deletion advantage over random) & Insertion AUC over random
    fracs_np = np.array(FRACS, dtype=np.float64)
    span = float(fracs_np[-1] - fracs_np[0])
    auc_summary: dict[str, Any] = {}
    for fill in ("gray", "blur"):
        auc_summary[fill] = {}
        for m in METHODS:
            del_advs, ins_advs, beats_del_125, beats_ins_125 = [], [], 0, 0
            for c in rand_cases:
                for l in DEEP_LANGS:
                    cd = np.array(c["deep"][l]["curves"][fill]["del"][m])
                    rd = np.array(c["deep"][l]["curves"][fill]["del"]["random"])
                    ci_v = np.array(c["deep"][l]["curves"][fill]["ins"][m])
                    ri_v = np.array(c["deep"][l]["curves"][fill]["ins"]["random"])
                    # Positive = method drops score MORE than random during deletion!
                    del_advs.append(float(np.trapezoid(rd - cd, fracs_np) / span))
                    # Positive = method rises score MORE than random during insertion!
                    ins_advs.append(float(np.trapezoid(ci_v - ri_v, fracs_np) / span))
                    if (rd[3] - cd[3]) > 0:  # index 3 = 12.5% area
                        beats_del_125 += 1
                    if (ci_v[3] - ri_v[3]) > 0:
                        beats_ins_125 += 1
            auc_summary[fill][m] = {
                "mean_del_auc_over_random": round(float(np.mean(del_advs)), 5),
                "mean_ins_auc_over_random": round(float(np.mean(ins_advs)), 5),
                "beats_random_del_125": int(beats_del_125),
                "beats_random_ins_125": int(beats_ins_125),
                "total_targets": n_r * n_dl,
            }

    # 4x4 Method x Method median Spearman agreement across 360 random targets
    method_matrix = np.ones((len(METHODS), len(METHODS)), dtype=np.float64)
    for a_i in range(len(METHODS)):
        for b_i in range(a_i + 1, len(METHODS)):
            key = f"{METHODS[a_i]}__{METHODS[b_i]}"
            vals = [c["deep"][l]["method_agreement"][key] for c in rand_cases for l in DEEP_LANGS]
            med = float(np.median(vals))
            method_matrix[a_i, b_i] = method_matrix[b_i, a_i] = round(med, 4)

    # 10x10 Language x Language mean spatial Spearman agreement per method across 36 random images
    lang_spatial_agree: dict[str, list[list[float]]] = {}
    for m in METHODS:
        mat = np.ones((n_dl, n_dl), dtype=np.float64)
        for i in range(n_dl):
            for j in range(i + 1, n_dl):
                la, lb = DEEP_LANGS[i], DEEP_LANGS[j]
                vals = [
                    spearmanr_np(
                        np.array(c["deep"][la]["maps"][m]),
                        np.array(c["deep"][lb]["maps"][m]),
                    )
                    for c in rand_cases
                ]
                mat[i, j] = mat[j, i] = round(float(np.mean(vals)), 4)
        lang_spatial_agree[m] = mat.tolist()

    # Quality & per-target diagnostic scatter points (all 360 random targets!)
    all_ig_res = [c["deep"][l]["quality"]["pixel_ig_res"] for c in rand_cases for l in DEEP_LANGS]
    all_lat_res = [c["deep"][l]["quality"]["latent_ig_res"] for c in rand_cases for l in DEEP_LANGS]
    all_lime_r2 = [c["deep"][l]["quality"]["lime_r2"] for c in rand_cases for l in DEEP_LANGS]
    all_lime_seed = [c["deep"][l]["quality"]["lime_seed_rho"] for c in rand_cases for l in DEEP_LANGS]
    all_blur_corrs = [
        v
        for c in rand_cases
        if c.get("blur_ig_corr")
        for v in c["blur_ig_corr"].values()
    ]

    scatter_points = []
    for c in rand_cases:
        for l in DEEP_LANGS:
            d = c["deep"][l]
            cd_lat = np.array(d["curves"]["gray"]["del"]["latent_ig"])
            cd_ig = np.array(d["curves"]["gray"]["del"]["pixel_ig"])
            cd_ch = np.array(d["curves"]["gray"]["del"]["chefer_map"])
            cd_lm = np.array(d["curves"]["gray"]["del"]["grid_lime"])
            rd = np.array(d["curves"]["gray"]["del"]["random"])
            scatter_points.append({
                "image_id": c["image_id"],
                "locale": c["locale"],
                "lang": l,
                "rank": d["rank"],
                "cosine": d["cosine"],
                "success": d["rank"] == 1,
                "lime_r2": d["quality"]["lime_r2"],
                "lime_seed_rho": d["quality"]["lime_seed_rho"],
                "pixel_ig_res": d["quality"]["pixel_ig_res"],
                "ig_lime_rho": d["method_agreement"]["pixel_ig__grid_lime"],
                "latent_chefer_rho": d["method_agreement"]["latent_ig__chefer_map"],
                "del_adv_latent": round(float(np.trapezoid(rd - cd_lat, fracs_np) / span), 5),
                "del_adv_chefer": round(float(np.trapezoid(rd - cd_ch, fracs_np) / span), 5),
                "del_adv_pixel_ig": round(float(np.trapezoid(rd - cd_ig, fracs_np) / span), 5),
                "del_adv_lime": round(float(np.trapezoid(rd - cd_lm, fracs_np) / span), 5),
            })

    summary = {
        "cohort_total": len(cohort),
        "random_images": n_r,
        "spotlight_images": len(cohort) - n_r,
        "deep_languages": DEEP_LANGS,
        "methods": METHODS,
        "fracs": FRACS,
        "k_patches": K_PATCHES,
        "quality_summary": {
            "total_random_targets": n_r * n_dl,
            "pixel_ig_pass_002": int(sum(r <= 0.002 for r in all_ig_res)),
            "pixel_ig_max_res": round(float(max(all_ig_res)), 6),
            "latent_ig_max_res": round(float(max(all_lat_res)), 6),
            "median_lime_r2": round(float(np.median(all_lime_r2)), 4),
            "lime_r2_below_05": int(sum(v < 0.5 for v in all_lime_r2)),
            "median_lime_seed_rho": round(float(np.median(all_lime_seed)), 4),
            "median_blur_ig_rho": round(float(np.median(all_blur_corrs)), 4) if all_blur_corrs else None,
            "blur_ig_targets": len(all_blur_corrs),
        },
        "auc_summary": auc_summary,
        "curves": agg_curves,
        "method_agreement_matrix": method_matrix.tolist(),
        "lang_spatial_agreement": lang_spatial_agree,
        "scatter_points": scatter_points,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    save_json(RESULTS_DIR / "microscope_summary.json", summary)
    print(f"[03] Done in {time.time() - t0:.1f}s! Saved microscope_summary.json.")
    print("[03] Quality summary:", summary["quality_summary"])
    print("[03] Faithfulness AUC (gray):", {m: auc_summary["gray"][m]["mean_del_auc_over_random"] for m in METHODS})
    print("[03] Insertion AUC (gray):   ", {m: auc_summary["gray"][m]["mean_ins_auc_over_random"] for m in METHODS})
    print("[03] Faithfulness AUC (blur):", {m: auc_summary["blur"][m]["mean_del_auc_over_random"] for m in METHODS})
    print("[03] Insertion AUC (blur):   ", {m: auc_summary["blur"][m]["mean_ins_auc_over_random"] for m in METHODS})


if __name__ == "__main__":
    main()
