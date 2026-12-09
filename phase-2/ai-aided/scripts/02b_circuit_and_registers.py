"""Pillar 2B: Dual-Encoder Attention vs. MLP Circuit Decomposition, 48-Block Causal
Mean-Ablation Sweeps (Text & Vision L1..L12), and Emergent ViT Register-Patch
Outlier Norm Profiling & Causal MAP-Head Knock-Out Experiments.
"""

from __future__ import annotations

import json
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
    save_json,
    spearmanr_np,
)


def eval_text_vecs_360(
    T_vecs: torch.Tensor,  # [36, 360, 768] unit-norm on GPU
    V_vecs: torch.Tensor,  # [360, 768] unit-norm on GPU
    sample_locales: np.ndarray,
    lang_to_idx: dict[str, int],
) -> dict[str, Any]:
    """Evaluate 360-way Recall@1, Mean Cosine, and Matching-Locale Delta across all 36 langs."""
    n_lang, n_s, _ = T_vecs.shape
    r1_list, cos_list, md_list = [], [], []
    for li, lang in enumerate(ALL_LANGS):
        S = T_vecs[li] @ V_vecs.T  # [360, 360]
        gt = S.diagonal()
        ranks = (S > gt.unsqueeze(1)).sum(dim=1) + 1
        r1_list.append(float((ranks == 1).float().mean().item()))
        gt_np = gt.cpu().numpy()
        cos_list.append(float(gt_np.mean()))
        mm = sample_locales == lang
        md_list.append(float(gt_np[mm].mean() - gt_np[~mm].mean()))
    return {
        "r1": float(np.mean(r1_list)),
        "mean_cos": float(np.mean(cos_list)),
        "match_delta": float(np.mean(md_list)),
        "pos_locales": int(sum(d > 0 for d in md_list)),
        "en_r1": float(r1_list[lang_to_idx["en"]]),
        "ja_r1": float(r1_list[lang_to_idx["ja"]]),
        "ja_match_delta": float(md_list[lang_to_idx["ja"]]),
    }


@torch.no_grad()
def run_text_circuits(
    model,
    processor,
    rows: list[dict[str, Any]],
    sample_idx: np.ndarray,
    sample_locales: np.ndarray,
    V_sample_gpu: torch.Tensor,  # [360, 768]
    V_fl_gpu: torch.Tensor,      # [768]
    fl_idx: int,
    device: str,
) -> dict[str, Any]:
    """1) Exact Linearized Direct Logit Attribution (Emb + 12 Attn + 12 MLP) at pos -1.
    2) 24 Causal Mean-Ablation sweeps (ablating each Text Attn_l and Text MLP_l across 12,960 captions).
    """
    t0 = time.time()
    tok = processor.tokenizer
    n_lang = len(ALL_LANGS)
    n_s = len(sample_idx)
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    # Pre-tokenize all 36 x 360 captions + Fairlady EN/JA captions
    all_ids = np.zeros((n_lang, n_s, 64), dtype=np.int64)
    for li, lang in enumerate(ALL_LANGS):
        caps = [rows[idx][lang]["caption"][0].lower() for idx in sample_idx]
        all_ids[li] = tok(caps, padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].numpy()

    fl_en_ids = tok([c.lower() for c in rows[fl_idx]["en"]["caption"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].to(device)
    fl_ja_ids = tok([c.lower() for c in rows[fl_idx]["ja"]["caption"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt")["input_ids"].to(device)

    # Pass 1: Clean forward pass collecting component deltas at pos -1 & dataset means for mean-ablation!
    # Components: 0=emb, 1..12=attn_1..12, 13..24=mlp_1..12
    print("[02b] Text Pass 1: Direct Logit Attribution + collecting layer component means...")
    mean_attn = torch.zeros((12, 64, 768), device=device, dtype=torch.float64)
    mean_mlp = torch.zeros((12, 64, 768), device=device, dtype=torch.float64)
    total_cnt = 0

    # Store per-component DLA scores [25, 36, 360]
    dla_scores = np.zeros((25, n_lang, n_s), dtype=np.float64)
    clean_T = torch.zeros((n_lang, n_s, 768), device=device, dtype=torch.float32)

    ln_f = model.text_model.final_layer_norm
    head_f = model.text_model.head
    W_head = head_f.weight  # [768, 768]
    ln_gamma = ln_f.weight  # [768]
    ln_eps = ln_f.eps

    bs = 180
    for li in range(n_lang):
        for start in range(0, n_s, bs):
            end = min(start + bs, n_s)
            inp = torch.from_numpy(all_ids[li, start:end]).to(device)  # [B, 64]
            h = model.text_model.embeddings(input_ids=inp)
            comps_last = [h[:, -1, :].clone()]  # index 0 = emb
            attn_lasts = []
            mlp_lasts = []

            for l_i, layer in enumerate(model.text_model.encoder.layers):
                a_delta = layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
                mean_attn[l_i] += a_delta.double().sum(dim=0)
                h = h + a_delta
                attn_lasts.append(a_delta[:, -1, :].clone())

                m_delta = layer.mlp(layer.layer_norm2(h))
                mean_mlp[l_i] += m_delta.double().sum(dim=0)
                h = h + m_delta
                mlp_lasts.append(m_delta[:, -1, :].clone())

            total_cnt += (end - start)
            h_last = h[:, -1, :]  # [B, 768]
            # Exact final pooled normalized vector
            h_ln = ln_f(h_last)
            t_raw = head_f(h_ln)
            t_norm = t_raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            t_unit = t_raw / t_norm
            clean_T[li, start:end] = t_unit

            # Exact linearized DLA through LayerNorm (centered / std) + Head weight + 1/||t_raw||
            std_last = torch.sqrt(h_last.var(dim=-1, unbiased=False, keepdim=True) + ln_eps)  # [B, 1]
            v_batch = V_sample_gpu[start:end]  # [B, 768]
            # Project v_batch back through W_head^T * ln_gamma / (std * ||t_raw||)
            # For any delta_c: contrib = <(delta_c - mean(delta_c)) * ln_gamma / std @ W_head^T, v_batch> / ||t_raw||
            v_proj = (v_batch @ W_head) * ln_gamma.unsqueeze(0) / (std_last * t_norm)  # [B, 768]
            all_c = [comps_last[0]] + attn_lasts + mlp_lasts  # 25 tensors of [B, 768]
            for ci, d_vec in enumerate(all_c):
                d_cent = d_vec - d_vec.mean(dim=-1, keepdim=True)
                dla_scores[ci, li, start:end] = (d_cent * v_proj).sum(dim=-1).cpu().numpy()

    mean_attn = (mean_attn / total_cnt).float()  # [12, 64, 768]
    mean_mlp = (mean_mlp / total_cnt).float()    # [12, 64, 768]

    # Baseline clean evaluation
    clean_metrics = eval_text_vecs_360(clean_T, V_sample_gpu, sample_locales, lang_to_idx)

    # Also compute Fairlady Z exact Text DLA (JA mean - EN mean)
    def fairlady_text_dla(ids_t: torch.Tensor) -> tuple[np.ndarray, float]:
        h = model.text_model.embeddings(input_ids=ids_t)
        c0 = h[:, -1, :].clone()
        al, ml = [], []
        for layer in model.text_model.encoder.layers:
            ad = layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
            h = h + ad
            al.append(ad[:, -1, :].clone())
            md = layer.mlp(layer.layer_norm2(h))
            h = h + md
            ml.append(md[:, -1, :].clone())
        h_last = h[:, -1, :]
        t_raw = head_f(ln_f(h_last))
        t_norm = t_raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        cos = float(((t_raw / t_norm) @ V_fl_gpu).mean().item())
        std_last = torch.sqrt(h_last.var(dim=-1, unbiased=False, keepdim=True) + ln_eps)
        v_proj = (V_fl_gpu.unsqueeze(0) @ W_head) * ln_gamma.unsqueeze(0) / (std_last * t_norm)
        out = []
        for d_vec in [c0] + al + ml:
            dc = d_vec - d_vec.mean(dim=-1, keepdim=True)
            out.append(float((dc * v_proj).sum(dim=-1).mean().item()))
        return np.array(out), cos

    fl_en_dla, fl_en_clean = fairlady_text_dla(fl_en_ids)
    fl_ja_dla, fl_ja_clean = fairlady_text_dla(fl_ja_ids)
    fl_gap_clean = fl_ja_clean - fl_en_clean

    # Summarize DLA per component (overall cosine contribution + matching-locale delta + Fairlady JA-EN!)
    dla_summary = []
    comp_names = ["emb"] + [f"attn_{l}" for l in range(1, 13)] + [f"mlp_{l}" for l in range(1, 13)]
    for ci, cname in enumerate(comp_names):
        mat = dla_scores[ci]  # [36, 360]
        md_per_lang = [float(mat[li, sample_locales == lang].mean() - mat[li, sample_locales != lang].mean()) for li, lang in enumerate(ALL_LANGS)]
        dla_summary.append({
            "component": cname,
            "kind": "emb" if ci == 0 else ("attn" if ci <= 12 else "mlp"),
            "layer": 0 if ci == 0 else (ci if ci <= 12 else ci - 12),
            "mean_cos_contrib": round(float(mat.mean()), 5),
            "match_delta_contrib": round(float(np.mean(md_per_lang)), 5),
            "ja_match_delta_contrib": round(float(md_per_lang[lang_to_idx["ja"]]), 5),
            "fairlady_en_contrib": round(float(fl_en_dla[ci]), 5),
            "fairlady_ja_contrib": round(float(fl_ja_dla[ci]), 5),
            "fairlady_gap_contrib": round(float(fl_ja_dla[ci] - fl_en_dla[ci]), 5),
        })

    # Pass 2: 24 Causal Mean-Ablation Sweeps (12 Text Attn + 12 Text MLP)
    print(f"[02b] Text Pass 2: 24 causal mean-ablation sweeps (clean R@1={clean_metrics['r1']*100:.2f}%, matchΔ={clean_metrics['match_delta']:+.4f})...")

    def run_text_ablated(ablate_kind: str, ablate_layer_0idx: int) -> dict[str, Any]:
        T_ab = torch.zeros((n_lang, n_s, 768), device=device, dtype=torch.float32)
        for li in range(n_lang):
            for start in range(0, n_s, bs):
                end = min(start + bs, n_s)
                inp = torch.from_numpy(all_ids[li, start:end]).to(device)
                h = model.text_model.embeddings(input_ids=inp)
                for l_i, layer in enumerate(model.text_model.encoder.layers):
                    if ablate_kind == "attn" and l_i == ablate_layer_0idx:
                        h = h + mean_attn[l_i].unsqueeze(0)
                    else:
                        h = h + layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
                    if ablate_kind == "mlp" and l_i == ablate_layer_0idx:
                        h = h + mean_mlp[l_i].unsqueeze(0)
                    else:
                        h = h + layer.mlp(layer.layer_norm2(h))
                t_raw = head_f(ln_f(h[:, -1, :]))
                T_ab[li, start:end] = t_raw / t_raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)

        m = eval_text_vecs_360(T_ab, V_sample_gpu, sample_locales, lang_to_idx)

        # Fairlady Z under same text block ablation
        def eval_fl(ids_t: torch.Tensor) -> float:
            h = model.text_model.embeddings(input_ids=ids_t)
            for l_i, layer in enumerate(model.text_model.encoder.layers):
                if ablate_kind == "attn" and l_i == ablate_layer_0idx:
                    h = h + mean_attn[l_i].unsqueeze(0)
                else:
                    h = h + layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
                if ablate_kind == "mlp" and l_i == ablate_layer_0idx:
                    h = h + mean_mlp[l_i].unsqueeze(0)
                else:
                    h = h + layer.mlp(layer.layer_norm2(h))
            t_raw = head_f(ln_f(h[:, -1, :]))
            t_u = t_raw / t_raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            return float((t_u @ V_fl_gpu).mean().item())

        fe = eval_fl(fl_en_ids)
        fj = eval_fl(fl_ja_ids)
        return {
            "kind": ablate_kind,
            "layer": ablate_layer_0idx + 1,
            "r1": round(m["r1"], 5),
            "r1_drop": round(clean_metrics["r1"] - m["r1"], 5),
            "match_delta": round(m["match_delta"], 5),
            "match_delta_drop": round(clean_metrics["match_delta"] - m["match_delta"], 5),
            "pos_locales": m["pos_locales"],
            "fairlady_en": round(fe, 5),
            "fairlady_ja": round(fj, 5),
            "fairlady_gap": round(fj - fe, 5),
            "fairlady_gap_drop": round(fl_gap_clean - (fj - fe), 5),
        }

    text_ablations = []
    for l_i in range(12):
        for kind in ("attn", "mlp"):
            res = run_text_ablated(kind, l_i)
            text_ablations.append(res)
            if l_i in (0, 5, 9, 10, 11):
                print(
                    f"  Text {kind.upper():4s} L{l_i+1:02d} ablated | R@1 drop={res['r1_drop']*100:+5.2f}pt "
                    f"| matchΔ drop={res['match_delta_drop']:+.5f} | Fairlady gap drop={res['fairlady_gap_drop']:+.4f}",
                    flush=True,
                )

    print(f"[02b] Text circuits finished in {time.time() - t0:.1f}s")
    return {
        "clean": {**{k: round(v, 5) if isinstance(v, float) else v for k, v in clean_metrics.items()},
                  "fairlady_en": round(fl_en_clean, 5), "fairlady_ja": round(fl_ja_clean, 5), "fairlady_gap": round(fl_gap_clean, 5)},
        "dla": dla_summary,
        "ablations": text_ablations,
    }


def run_vision_circuits_and_registers(
    model,
    processor,
    rows: list[dict[str, Any]],
    sample_idx: np.ndarray,
    sample_locales: np.ndarray,
    T_sample_gpu: torch.Tensor,  # [36, 360, 768]
    fl_idx: int,
    device: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """1) Vision 24-Block Causal Mean-Ablation (Vision Attn_1..12 & MLP_1..12) + Gradient*Delta DLA on Fairlady & 360 images.
    2) Emergent ViT Register Patch L2-Norm Profiling + Causal MAP-Head Register Knock-Out (k=0..32 vs Random).
    3) Register-Filtered Latent-IG Alignment & Faithfulness Check across unbiased 36 random images.
    """
    t0 = time.time()
    n_s = len(sample_idx)
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    # Load all 360 pixel_values once into RAM (360 x 3 x 256 x 256 float32 = ~280 MB -> instant GPU sweeps!)
    print("[02b] Loading 360 images + Fairlady pixel_values into memory...")
    pv_list = []
    bs = 36
    for start in range(0, n_s, bs):
        end = min(start + bs, n_s)
        imgs = [load_rgb_image(rows[idx]["image/key"]) for idx in sample_idx[start:end]]
        pv_list.append(processor(images=imgs, return_tensors="pt")["pixel_values"])
    pv_all = torch.cat(pv_list, dim=0)  # [360, 3, 256, 256] on CPU

    fl_pv = processor(images=[load_rgb_image(FAIRLADY_ID)], return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():
        t_fl_en = model.text_model(**processor(text=[c.lower() for c in rows[fl_idx]["en"]["caption"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)).pooler_output
        t_fl_en = t_fl_en / t_fl_en.norm(dim=-1, keepdim=True)
        t_fl_ja = model.text_model(**processor(text=[c.lower() for c in rows[fl_idx]["ja"]["caption"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(device)).pooler_output
        t_fl_ja = t_fl_ja / t_fl_ja.norm(dim=-1, keepdim=True)

    # Pass 1: Clean vision pass collecting layer component means [12, 256, 768], L12 patch L2 norms [360, 256], and MAP attn [360, 12, 256]!
    print("[02b] Vision Pass 1: Collecting component means, L12 patch L2 norms & MAP attention weights...")
    mean_v_attn = torch.zeros((12, 256, 768), device=device, dtype=torch.float64)
    mean_v_mlp = torch.zeros((12, 256, 768), device=device, dtype=torch.float64)
    clean_V = torch.zeros((n_s, 768), device=device, dtype=torch.float32)
    h_pre_ln_norms = np.zeros((n_s, 256), dtype=np.float64)
    h_post_ln_all = torch.zeros((n_s, 256, 768), dtype=torch.float32)  # CPU cache for instant MAP knock-outs!
    map_attn_mean_360 = np.zeros((n_s, 256), dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_s, bs):
            end = min(start + bs, n_s)
            pv = pv_all[start:end].to(device)
            h = model.vision_model.embeddings(pv)
            for l_i, layer in enumerate(model.vision_model.encoder.layers):
                ad = layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
                mean_v_attn[l_i] += ad.double().sum(dim=0)
                h = h + ad
                md = layer.mlp(layer.layer_norm2(h))
                mean_v_mlp[l_i] += md.double().sum(dim=0)
                h = h + md
            # Raw L12 patch L2 norm BEFORE post_layernorm (classic Darcet et al. register-norm test!)
            h_pre_ln_norms[start:end] = h.norm(dim=-1).cpu().numpy()
            h_ln = model.vision_model.post_layernorm(h)
            h_post_ln_all[start:end] = h_ln.cpu()
            v_pool = model.vision_model.head(h_ln)
            clean_V[start:end] = v_pool / v_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)

            probe = model.vision_model.head.probe.repeat(end - start, 1, 1)
            _, mw = model.vision_model.head.attention(probe, h_ln, h_ln, need_weights=True, average_attn_weights=False)
            map_attn_mean_360[start:end] = mw.squeeze(2).mean(dim=1).cpu().numpy()  # [B, 256]

    mean_v_attn = (mean_v_attn / n_s).float()
    mean_v_mlp = (mean_v_mlp / n_s).float()
    clean_v_metrics = eval_text_vecs_360(T_sample_gpu, clean_V, sample_locales, lang_to_idx)

    # Fairlady clean vision pass + exact Grad*Delta per-block circuit attribution!
    def fairlady_vision_grad_dla() -> tuple[list[dict[str, Any]], float, float]:
        h = model.vision_model.embeddings(fl_pv)
        deltas = [("emb", 0, h)]
        for l_i, layer in enumerate(model.vision_model.encoder.layers):
            ad = layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
            h = h + ad
            deltas.append(("attn", l_i + 1, ad))
            md = layer.mlp(layer.layer_norm2(h))
            h = h + md
            deltas.append(("mlp", l_i + 1, md))
        h_final = h
        h_final.retain_grad()
        v_pool = model.vision_model.head(model.vision_model.post_layernorm(h_final))
        v_u = v_pool / v_pool.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        s_en = (v_u @ t_fl_en.T).mean()
        s_ja = (v_u @ t_fl_ja.T).mean()

        g_en = torch.autograd.grad(s_en, h_final, retain_graph=True)[0].detach()  # [1, 256, 768]
        g_ja = torch.autograd.grad(s_ja, h_final)[0].detach()
        out = []
        for kind, lay, dv in deltas:
            ce = float((g_en * dv.detach()).sum().item())
            cj = float((g_ja * dv.detach()).sum().item())
            out.append({
                "component": f"{kind}_{lay}" if lay > 0 else "emb",
                "kind": kind,
                "layer": lay,
                "fairlady_en_contrib": round(ce, 5),
                "fairlady_ja_contrib": round(cj, 5),
                "fairlady_gap_contrib": round(cj - ce, 5),
            })
        return out, float(s_en.item()), float(s_ja.item())

    fl_v_dla, fl_en_clean, fl_ja_clean = fairlady_vision_grad_dla()
    fl_gap_clean = fl_ja_clean - fl_en_clean

    # Pass 2: 24 Causal Mean-Ablation Sweeps in the Vision Transformer!
    print(f"[02b] Vision Pass 2: 24 causal mean-ablation sweeps (clean R@1={clean_v_metrics['r1']*100:.2f}%, matchΔ={clean_v_metrics['match_delta']:+.4f})...")
    vision_ablations = []
    with torch.no_grad():
        for l_i in range(12):
            for kind in ("attn", "mlp"):
                V_ab = torch.zeros((n_s, 768), device=device, dtype=torch.float32)
                for start in range(0, n_s, bs):
                    end = min(start + bs, n_s)
                    pv = pv_all[start:end].to(device)
                    h = model.vision_model.embeddings(pv)
                    for li_cur, layer in enumerate(model.vision_model.encoder.layers):
                        if kind == "attn" and li_cur == l_i:
                            h = h + mean_v_attn[li_cur].unsqueeze(0)
                        else:
                            h = h + layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)[0]
                        if kind == "mlp" and li_cur == l_i:
                            h = h + mean_v_mlp[li_cur].unsqueeze(0)
                        else:
                            h = h + layer.mlp(layer.layer_norm2(h))
                    vp = model.vision_model.head(model.vision_model.post_layernorm(h))
                    V_ab[start:end] = vp / vp.norm(dim=-1, keepdim=True).clamp(min=1e-12)

                m = eval_text_vecs_360(T_sample_gpu, V_ab, sample_locales, lang_to_idx)

                # Fairlady Z under same Vision block ablation
                hf = model.vision_model.embeddings(fl_pv)
                for li_cur, layer in enumerate(model.vision_model.encoder.layers):
                    if kind == "attn" and li_cur == l_i:
                        hf = hf + mean_v_attn[li_cur].unsqueeze(0)
                    else:
                        hf = hf + layer.self_attn(hidden_states=layer.layer_norm1(hf), attention_mask=None)[0]
                    if kind == "mlp" and li_cur == l_i:
                        hf = hf + mean_v_mlp[li_cur].unsqueeze(0)
                    else:
                        hf = hf + layer.mlp(layer.layer_norm2(hf))
                vf = model.vision_model.head(model.vision_model.post_layernorm(hf))
                vf = vf / vf.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                fe = float((vf @ t_fl_en.T).mean().item())
                fj = float((vf @ t_fl_ja.T).mean().item())

                rec = {
                    "kind": kind,
                    "layer": l_i + 1,
                    "r1": round(m["r1"], 5),
                    "r1_drop": round(clean_v_metrics["r1"] - m["r1"], 5),
                    "match_delta": round(m["match_delta"], 5),
                    "match_delta_drop": round(clean_v_metrics["match_delta"] - m["match_delta"], 5),
                    "pos_locales": m["pos_locales"],
                    "fairlady_en": round(fe, 5),
                    "fairlady_ja": round(fj, 5),
                    "fairlady_gap": round(fj - fe, 5),
                    "fairlady_gap_drop": round(fl_gap_clean - (fj - fe), 5),
                }
                vision_ablations.append(rec)
                if l_i in (0, 5, 8, 9, 10, 11):
                    print(
                        f"  Vision {kind.upper():4s} L{l_i+1:02d} ablated | R@1 drop={rec['r1_drop']*100:+5.2f}pt "
                        f"| matchΔ drop={rec['match_delta_drop']:+.5f} | Fairlady gap drop={rec['fairlady_gap_drop']:+.4f}",
                        flush=True,
                    )

    # =========================================================================
    # EXPERIMENT 2: EMERGENT ViT REGISTER PATCHES & CAUSAL MAP KNOCK-OUT!
    # =========================================================================
    print("[02b] Experiment 2: Emergent ViT Register Patch Outlier Norms & Causal MAP Knock-Out...")
    mean_patch_norm = h_pre_ln_norms.mean(axis=0)        # [256]
    mean_map_attn = map_attn_mean_360.mean(axis=0)       # [256]
    med_norm = float(np.median(mean_patch_norm))
    max_norm = float(np.max(mean_patch_norm))
    norm_ratio = mean_patch_norm / med_norm

    # Rank patches by mean MAP attention (register hubs!)
    reg_order = np.argsort(-mean_map_attn)  # [256]
    top16_regs = [int(p) for p in reg_order[:16]]
    top16_attn_share = float(mean_map_attn[reg_order[:16]].sum())
    top8_attn_share = float(mean_map_attn[reg_order[:8]].sum())
    norm_vs_attn_rho = spearmanr_np(mean_patch_norm, mean_map_attn)

    print(
        f"[02b] Patch L2 norm: median={med_norm:.2f}, max={max_norm:.2f} ({max_norm/med_norm:.2f}x median!) | "
        f"Top-8 patches hold {top8_attn_share*100:.1f}% of ALL MAP attention, Top-16 hold {top16_attn_share*100:.1f}% | "
        f"Spearman(L2 norm, MAP attn) = {norm_vs_attn_rho:.4f}"
    )
    print(f"[02b] Top-8 Register Coordinates (row, col): {[(p // 16, p % 16) for p in top16_regs[:8]]}")

    # Causal MAP-Head Attention Masking helper (exact manual multihead attention with key mask!)
    head_mod = model.vision_model.head
    attn_m = head_mod.attention
    w_q, w_k, w_v = attn_m.in_proj_weight.chunk(3, dim=0)
    b_q, b_k, b_v = attn_m.in_proj_bias.chunk(3, dim=0)
    E, H, hd = 768, 12, 64

    @torch.no_grad()
    def run_map_head_masked(h_ln_batch: torch.Tensor, mask_indices: list[int]) -> torch.Tensor:
        B = h_ln_batch.shape[0]
        probe = head_mod.probe.repeat(B, 1, 1)
        Q = F.linear(probe, w_q, b_q).view(B, 1, H, hd).transpose(1, 2)
        K = F.linear(h_ln_batch, w_k, b_k).view(B, 256, H, hd).transpose(1, 2)
        V = F.linear(h_ln_batch, w_v, b_v).view(B, 256, H, hd).transpose(1, 2)
        logits = (Q @ K.transpose(-2, -1)) / math.sqrt(hd)  # [B, 12, 1, 256]
        if mask_indices:
            logits[:, :, :, mask_indices] = -1e9
        w = logits.softmax(dim=-1)
        ctx = (w @ V).transpose(1, 2).reshape(B, 1, E)
        out_a = attn_m.out_proj(ctx)
        out_p = (out_a + head_mod.mlp(head_mod.layernorm(out_a)))[:, 0, :]
        return out_p / out_p.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    # Precompute Fairlady h_ln
    with torch.no_grad():
        fl_h_ln = model.vision_model.post_layernorm(model.vision_model.encoder(model.vision_model.embeddings(fl_pv)).last_hidden_state)
        h_ln_360_gpu = h_post_ln_all.to(device)  # [360, 256, 768] ~280 MB on RTX 5090!

    # Verify k=0 exact match with clean_V
    v0_check = run_map_head_masked(h_ln_360_gpu, [])
    assert float((v0_check - clean_V).abs().max().item()) < 1e-4, "Masked MAP head mismatch at k=0!"

    k_sweep = [0, 1, 2, 4, 8, 12, 16, 24, 32]
    rng = np.random.default_rng(SEED + 99)
    non_reg_pool = [int(p) for p in reg_order[32:]]  # normal non-register patches for fair random control
    knockout_curve = []

    for k in k_sweep:
        # 1. Knock out top-k Register patches
        reg_mask = [int(p) for p in reg_order[:k]]
        V_reg = run_map_head_masked(h_ln_360_gpu, reg_mask)
        m_reg = eval_text_vecs_360(T_sample_gpu, V_reg, sample_locales, lang_to_idx)
        vf_reg = run_map_head_masked(fl_h_ln, reg_mask)
        fl_en_reg = float((vf_reg @ t_fl_en.T).mean().item())
        fl_ja_reg = float((vf_reg @ t_fl_ja.T).mean().item())

        # 2. Knock out k Random normal patches (average of 5 random draws!)
        if k == 0:
            rand_r1, rand_md, rand_fl_gap = m_reg["r1"], m_reg["match_delta"], fl_ja_reg - fl_en_reg
        else:
            r_r1s, r_mds, r_fgs = [], [], []
            for _ in range(5):
                rm = [int(x) for x in rng.choice(non_reg_pool, size=k, replace=False)]
                V_r = run_map_head_masked(h_ln_360_gpu, rm)
                mr = eval_text_vecs_360(T_sample_gpu, V_r, sample_locales, lang_to_idx)
                vf_r = run_map_head_masked(fl_h_ln, rm)
                r_r1s.append(mr["r1"])
                r_mds.append(mr["match_delta"])
                r_fgs.append(float((vf_r @ t_fl_ja.T).mean().item()) - float((vf_r @ t_fl_en.T).mean().item()))
            rand_r1 = float(np.mean(r_r1s))
            rand_md = float(np.mean(r_mds))
            rand_fl_gap = float(np.mean(r_fgs))

        rec = {
            "k_masked": k,
            "attn_mass_removed": round(float(mean_map_attn[reg_mask].sum()) if k > 0 else 0.0, 4),
            "reg_r1": round(m_reg["r1"], 5),
            "rand_r1": round(rand_r1, 5),
            "reg_match_delta": round(m_reg["match_delta"], 5),
            "rand_match_delta": round(rand_md, 5),
            "reg_pos_locales": m_reg["pos_locales"],
            "reg_fairlady_en": round(fl_en_reg, 5),
            "reg_fairlady_ja": round(fl_ja_reg, 5),
            "reg_fairlady_gap": round(fl_ja_reg - fl_en_reg, 5),
            "rand_fairlady_gap": round(rand_fl_gap, 5),
            "reg_cos": round(m_reg["mean_cos"], 5),
        }
        knockout_curve.append(rec)
        print(
            f"  MAP Knock-Out k={k:2d} (attn={rec['attn_mass_removed']*100:5.1f}%) | "
            f"Reg R@1={rec['reg_r1']*100:5.2f}% vs Rand={rec['rand_r1']*100:5.2f}% "
            f"| Reg matchΔ={rec['reg_match_delta']:+.4f} ({rec['reg_pos_locales']}/36) "
            f"| Fairlady gap={rec['reg_fairlady_gap']:+.4f} vs Rand={rec['rand_fairlady_gap']:+.4f}",
            flush=True,
        )

    # 3. Quantify Register Attribution Share across ALL 360 unbiased random microscope targets!
    print("[02b] Measuring Register Attribution Mass & Register-Suppressed Spatial Alignment across 360 unbiased targets...")
    cohort = json.loads((RESULTS_DIR / "cohort.json").read_text())
    cases_dir = RESULTS_DIR / "microscope_cases"
    rand_ids = [c["image_id"] for c in cohort if c["group"] == "random_36"]

    latent_abs_mean = np.zeros(256, dtype=np.float64)
    reg16_mask_bool = np.zeros(256, dtype=bool)
    reg16_mask_bool[top16_regs] = True
    nonreg_bool = ~reg16_mask_bool

    reg16_latent_shares, reg16_chefer_shares, reg16_pixel_shares = [], [], []
    rho_lat_pix_all, rho_lat_pix_nonreg = [], []
    rho_lat_lime_all, rho_lat_lime_nonreg = [], []
    rho_ch_pix_all, rho_ch_pix_nonreg = [], []

    for img_id in rand_ids:
        c = json.loads((cases_dir / f"case_{img_id}.json").open().read())
        for l in DEEP_LANGS:
            m_lat = np.array(c["deep"][l]["maps"]["latent_ig"], dtype=np.float64).ravel()
            m_ch = np.array(c["deep"][l]["maps"]["chefer_map"], dtype=np.float64).ravel()
            m_pix = np.array(c["deep"][l]["maps"]["pixel_ig"], dtype=np.float64).ravel()
            m_lm = np.array(c["deep"][l]["maps"]["grid_lime"], dtype=np.float64).ravel()

            lat_abs = np.abs(m_lat)
            latent_abs_mean += lat_abs / (len(rand_ids) * len(DEEP_LANGS))

            reg16_latent_shares.append(float(lat_abs[reg16_mask_bool].sum() / max(lat_abs.sum(), 1e-12)))
            reg16_chefer_shares.append(float(m_ch[reg16_mask_bool].sum() / max(m_ch.sum(), 1e-12)))
            pix_abs = np.abs(m_pix)
            reg16_pixel_shares.append(float(pix_abs[reg16_mask_bool].sum() / max(pix_abs.sum(), 1e-12)))

            rho_lat_pix_all.append(spearmanr_np(m_lat, m_pix))
            rho_lat_pix_nonreg.append(spearmanr_np(m_lat[nonreg_bool], m_pix[nonreg_bool]))
            rho_lat_lime_all.append(spearmanr_np(m_lat, m_lm))
            rho_lat_lime_nonreg.append(spearmanr_np(m_lat[nonreg_bool], m_lm[nonreg_bool]))
            rho_ch_pix_all.append(spearmanr_np(m_ch, m_pix))
            rho_ch_pix_nonreg.append(spearmanr_np(m_ch[nonreg_bool], m_pix[nonreg_bool]))

    xai_reg_audit = {
        "top16_area_pct": round(100.0 * 16 / 256, 2),  # 6.25% of image area!
        "top16_map_attn_pct": round(100.0 * top16_attn_share, 2),
        "top8_map_attn_pct": round(100.0 * top8_attn_share, 2),
        "top16_latent_ig_mass_pct": round(100.0 * float(np.mean(reg16_latent_shares)), 2),
        "top16_chefer_mass_pct": round(100.0 * float(np.mean(reg16_chefer_shares)), 2),
        "top16_pixel_ig_mass_pct": round(100.0 * float(np.mean(reg16_pixel_shares)), 2),
        "med_rho_latent_pixel_all": round(float(np.median(rho_lat_pix_all)), 4),
        "med_rho_latent_pixel_nonreg": round(float(np.median(rho_lat_pix_nonreg)), 4),
        "med_rho_latent_lime_all": round(float(np.median(rho_lat_lime_all)), 4),
        "med_rho_latent_lime_nonreg": round(float(np.median(rho_lat_lime_nonreg)), 4),
        "med_rho_chefer_pixel_all": round(float(np.median(rho_ch_pix_all)), 4),
        "med_rho_chefer_pixel_nonreg": round(float(np.median(rho_ch_pix_nonreg)), 4),
    }
    print("[02b] Register XAI Mass Audit (Top-16 = 6.25% of area):", xai_reg_audit)

    # Fairlady patch L2 norms [16x16] too
    with torch.no_grad():
        hf = model.vision_model.embeddings(fl_pv)
        for layer in model.vision_model.encoder.layers:
            hf = layer(hf, attention_mask=None)
        fl_patch_norms = hf[0].norm(dim=-1).cpu().numpy()

    vision_circuits = {
        "clean": {**{k: round(v, 5) if isinstance(v, float) else v for k, v in clean_v_metrics.items()},
                  "fairlady_en": round(fl_en_clean, 5), "fairlady_ja": round(fl_ja_clean, 5), "fairlady_gap": round(fl_gap_clean, 5)},
        "fairlady_grad_dla": fl_v_dla,
        "ablations": vision_ablations,
    }

    register_analysis = {
        "median_patch_l2_norm": round(med_norm, 3),
        "max_patch_l2_norm": round(max_norm, 3),
        "max_to_median_norm_ratio": round(max_norm / med_norm, 2),
        "norm_vs_map_attn_spearman": round(norm_vs_attn_rho, 4),
        "top16_register_indices": top16_regs,
        "top16_register_coords": [[int(p // 16), int(p % 16)] for p in top16_regs],
        "mean_patch_norm_16x16": [[round(float(v), 3) for v in row] for row in mean_patch_norm.reshape(16, 16)],
        "norm_ratio_16x16": [[round(float(v), 3) for v in row] for row in norm_ratio.reshape(16, 16)],
        "mean_map_attn_16x16": [[round(float(v), 5) for v in row] for row in mean_map_attn.reshape(16, 16)],
        "mean_latent_abs_16x16": [[round(float(v), 5) for v in row] for row in latent_abs_mean.reshape(16, 16)],
        "fairlady_patch_norm_16x16": [[round(float(v), 3) for v in row] for row in fl_patch_norms.reshape(16, 16)],
        "knockout_curve": knockout_curve,
        "xai_register_audit": xai_reg_audit,
    }
    print(f"[02b] Vision circuits + register knock-out finished in {time.time() - t0:.1f}s")
    return vision_circuits, register_analysis


def main() -> None:
    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_xm3600()
    locales = np.array([r["image/locale"] for r in rows])
    image_ids = [r["image/key"] for r in rows]
    fl_idx = image_ids.index(FAIRLADY_ID)

    # Exact same stratified 360-image corpus as Pillar 2!
    rng = np.random.default_rng(SEED + 2)
    sample_idx_list = []
    for loc in ALL_LANGS:
        picked = rng.choice(np.where(locales == loc)[0], size=10, replace=False)
        sample_idx_list.extend(int(x) for x in picked)
    sample_idx = np.array(sample_idx_list, dtype=np.int32)
    sample_locales = locales[sample_idx]

    gallery_v = np.load(RESULTS_DIR / "gallery_image_features.npy")
    text_first = np.load(RESULTS_DIR / "text_first_features.npy").astype(np.float32)
    V_sample_gpu = torch.from_numpy(gallery_v[sample_idx]).to(device)
    V_fl_gpu = torch.from_numpy(gallery_v[fl_idx]).to(device)
    T_sample_gpu = torch.from_numpy(text_first[:, sample_idx, :]).to(device)

    model, processor = load_model_and_processor(device=device, eager=True)

    text_circuits = run_text_circuits(
        model, processor, rows, sample_idx, sample_locales, V_sample_gpu, V_fl_gpu, fl_idx, device
    )
    vision_circuits, register_analysis = run_vision_circuits_and_registers(
        model, processor, rows, sample_idx, sample_locales, T_sample_gpu, fl_idx, device
    )

    out = {
        "sample_size": int(len(sample_idx)),
        "text_circuits": text_circuits,
        "vision_circuits": vision_circuits,
        "register_analysis": register_analysis,
        "elapsed_seconds": round(time.time() - t_all, 2),
    }
    save_json(RESULTS_DIR / "circuits_and_registers.json", out)
    print(f"[02b] ALL DONE in {time.time() - t_all:.1f}s! Saved circuits_and_registers.json.")


if __name__ == "__main__":
    main()
