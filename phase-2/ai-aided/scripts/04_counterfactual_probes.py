"""Pillar 4: Systematic Controlled Counterfactual Probe Lab across 8 multi-cultural Spotlight cases.
Tests Specificity / Parallel Translation / Typo-Fix / OCR / Wrong-Attribute / Wrong-Object in BOTH
the local language and English (with exact 3,600-gallery ranks & LOTO token attribution),
plus Visual Foreground vs Background occlusion impact!
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    ALL_LANGS,
    LANG_META,
    RESULTS_DIR,
    load_model_and_processor,
    load_rgb_image,
    load_xm3600,
    save_json,
)

# Eight tightly controlled multi-script counterfactual probes (clearly documented as AI-assisted controlled text probes)
COUNTERFACTUAL_SPECS: list[dict[str, Any]] = [
    {
        "image_id": "9e747c390b4ab847",
        "title": "Fairlady Z — Named Model vs Generic Car",
        "local_lang": "ja",
        "hypothesis": "Does naming the exact car model ('Fairlady Z') reverse the Phase I JA > EN advantage when content is matched?",
        "probes": {
            "generic": {
                "en": "A white car displayed indoors.",
                "local": "室内に展示されている白い車",
                "gloss": "A white car displayed indoors.",
            },
            "specific": {
                "en": "A white Nissan Fairlady Z vintage car displayed indoors.",
                "local": "室内に展示されている白い日産フェアレディzのビンテージカー",
                "gloss": "A white Nissan Fairlady Z vintage car displayed indoors.",
            },
            "wrong_attr": {
                "en": "A red Nissan Fairlady Z vintage car displayed indoors.",
                "local": "室内に展示されている赤い日産フェアレディzのビンテージカー",
                "gloss": "Wrong color (red instead of white).",
            },
            "wrong_obj": {
                "en": "A white vintage motorcycle displayed indoors.",
                "local": "室内に展示されている白いビンテージバイク",
                "gloss": "Wrong object (motorcycle instead of car).",
            },
        },
    },
    {
        "image_id": "81215d676e654a93",
        "title": "Blue Display Car — Concise vs Verbose Reversal",
        "local_lang": "ja",
        "hypothesis": "Why did Japanese fail on another Japanese car museum photo? Testing concise Japanese vs verbose clutter.",
        "probes": {
            "generic": {
                "en": "A blue car indoors.",
                "local": "室内の青い車",
                "gloss": "A blue car indoors.",
            },
            "specific": {
                "en": "A front view of a blue vintage car on display indoors.",
                "local": "室内に展示されている青いビンテージカーの正面",
                "gloss": "Front view of a blue vintage car on display indoors (concise).",
            },
            "wrong_attr": {
                "en": "A front view of a yellow vintage car on display indoors.",
                "local": "室内に展示されている黄色いビンテージカーの正面",
                "gloss": "Wrong color (yellow instead of blue).",
            },
            "wrong_obj": {
                "en": "A front view of a blue bus on display indoors.",
                "local": "室内に展示されている青いバスの正面",
                "gloss": "Wrong object (bus instead of car).",
            },
        },
    },
    {
        "image_id": "5902905cc28f32de",
        "title": "Tantanmen Ramen — Cultural Dish Naming",
        "local_lang": "ja",
        "hypothesis": "Original English wrote vague 'food recipe in a white plate' (Rank 62). Does naming 'tantanmen ramen' rescue English?",
        "probes": {
            "generic": {
                "en": "A bowl of food with a black spoon.",
                "local": "黒いスプーンと白い器に入った料理",
                "gloss": "A bowl of food with a black spoon.",
            },
            "specific": {
                "en": "A white bowl of tantanmen ramen with minced meat, spinach, green onions and a black ladle.",
                "local": "白いどんぶりに入ったひき肉とほうれん草とネギの担々麺ラーメンと黒いレンゲ",
                "gloss": "White bowl of tantanmen ramen with minced meat, spinach, scallions & black ladle.",
            },
            "wrong_attr": {
                "en": "A blue bowl of cold soba noodles with minced meat and a black ladle.",
                "local": "青いどんぶりに入った冷たいそばとひき肉と黒いレンゲ",
                "gloss": "Wrong dish & bowl color (blue bowl, cold soba).",
            },
            "wrong_obj": {
                "en": "A white plate of chocolate cake with a black spoon.",
                "local": "黒いスプーンと白い皿のチョコレートケーキ",
                "gloss": "Wrong object (chocolate cake).",
            },
        },
    },
    {
        "image_id": "0c78eab0bc0b64cb",
        "title": "French Counterexample — Single-Letter Typo ('Bete' vs 'Bette')",
        "local_lang": "fr",
        "hypothesis": "Original French wrote 'Bete' (beast/silly) instead of 'Bette à carde' (Swiss chard). Does fixing that spelling restore Rank 1?",
        "probes": {
            "generic": {
                "en": "A close-up of green leaves.",
                "local": "Gros plan de feuilles vertes.",
                "gloss": "A close-up of green leaves.",
            },
            "specific": {
                "en": "A close-up of purple and green Swiss chard leaves.",
                "local": "Gros plan de feuilles de bette à carde violettes et vertes.",
                "gloss": "Fixed French spelling: 'bette à carde' (Swiss chard).",
            },
            "wrong_attr": {
                "en": "A close-up of dry brown dead leaves.",
                "local": "Gros plan de feuilles mortes marron et sèches.",
                "gloss": "Wrong attribute (dry brown dead leaves).",
            },
            "wrong_obj": {
                "en": "A close-up of purple and green butterflies.",
                "local": "Gros plan de papillons violets et verts.",
                "gloss": "Wrong object (butterflies).",
            },
        },
    },
    {
        "image_id": "ed7e4bdc0445d0c1",
        "title": "Hindi Counterexample — Script & Conciseness Gap",
        "local_lang": "hi",
        "hypothesis": "Hindi lost on a Hindi-locale squirrel photo. When matched to concise parallel text, does Hindi still trail English due to cone collapse?",
        "probes": {
            "generic": {
                "en": "An animal in a tree.",
                "local": "पेड़ पर एक जानवर।",
                "gloss": "An animal in a tree.",
            },
            "specific": {
                "en": "A squirrel on a pine tree under a blue sky.",
                "local": "नीले आकाश के नीचे चीड़ के पेड़ पर गिलहरी।",
                "gloss": "A squirrel on a pine tree under a blue sky.",
            },
            "wrong_attr": {
                "en": "A white polar bear on a pine tree under a blue sky.",
                "local": "नीले आकाश के नीचे चीड़ के पेड़ पर सफेद ध्रुवीय भालू।",
                "gloss": "Wrong animal (polar bear).",
            },
            "wrong_obj": {
                "en": "A wooden boat floating on a river.",
                "local": "नदी पर तैरती लकड़ी की नाव।",
                "gloss": "Wrong scene (boat on river).",
            },
        },
    },
    {
        "image_id": "07f240fea1a3fc77",
        "title": "Russian OCR Win — Reading 'BTA' Text on the Car",
        "local_lang": "ru",
        "hypothesis": "Russian cited the visible 'BTA' inscription on the bumper (Rank 1 vs EN Rank 13). Does adding 'BTA' to English trigger cross-lingual OCR?",
        "probes": {
            "generic": {
                "en": "A side view of a gray and red car.",
                "local": "Вид сбоку на серо-красный автомобиль.",
                "gloss": "A side view of a gray and red car (no text mentioned).",
            },
            "specific": {
                "en": "A red and gray car with the inscription BTA on the bumper.",
                "local": "Красно-серый автомобиль с надписью BTA на бампере.",
                "gloss": "Red and gray car with inscription 'BTA' on the bumper.",
            },
            "wrong_attr": {
                "en": "A red and gray car with the inscription TAXI on the bumper.",
                "local": "Красно-серый автомобиль с надписью TAXI на бампере.",
                "gloss": "Wrong OCR text ('TAXI' instead of 'BTA').",
            },
            "wrong_obj": {
                "en": "A green train with the inscription BTA on a bridge.",
                "local": "Зелёный поезд с надписью BTA на мосту.",
                "gloss": "Wrong object (green train with BTA).",
            },
        },
    },
    {
        "image_id": "7156fe1da054a44d",
        "title": "Arabic Mountain Ruins — 'Rocks.' vs Architectural Context",
        "local_lang": "ar",
        "hypothesis": "Original English wrote a single word 'Rocks.' (Rank 155) while Arabic described ancient mountain stone ruins.",
        "probes": {
            "generic": {
                "en": "Rocks on a mountain.",
                "local": "صخور على جبل.",
                "gloss": "Rocks on a mountain.",
            },
            "specific": {
                "en": "Ruins of ancient stone houses built into a rocky mountain cliff.",
                "local": "بقايا بيوت حجرية قديمة مبنية في جرف جبلي صخري.",
                "gloss": "Ruins of ancient stone houses built into a rocky mountain cliff.",
            },
            "wrong_attr": {
                "en": "Modern glass skyscrapers built into a snowy glacier.",
                "local": "ناطحات سحاب زجاجية حديثة مبنية على جبل جليدي.",
                "gloss": "Wrong era & material (modern glass on snow).",
            },
            "wrong_obj": {
                "en": "A crowded beach with umbrellas by the ocean.",
                "local": "شاطئ مزدحم بالمظلات بجانب المحيط.",
                "gloss": "Wrong scene (crowded beach).",
            },
        },
    },
    {
        "image_id": "ce11d9840137927b",
        "title": "Chinese Stir-Fried Clams — Exact Dish vs 'Food Item'",
        "local_lang": "zh",
        "hypothesis": "Chinese named 'spicy stir-fried clams' (Rank 1) while English said generic 'Food item in the white plate' (Rank 27).",
        "probes": {
            "generic": {
                "en": "A plate of food on a white table.",
                "local": "白色桌子上的一盘食物。",
                "gloss": "A plate of food on a white table.",
            },
            "specific": {
                "en": "Spicy stir-fried clams with chili peppers on a white plate.",
                "local": "白色盘子里装着带辣椒的辣炒蛤蜊。",
                "gloss": "Spicy stir-fried clams with chili peppers on a white plate.",
            },
            "wrong_attr": {
                "en": "Fresh green salad with strawberries on a white plate.",
                "local": "白色盘子里装着带草莓的新鲜绿色沙拉。",
                "gloss": "Wrong dish (strawberry green salad).",
            },
            "wrong_obj": {
                "en": "An empty black frying pan on a wooden stove.",
                "local": "木制炉灶上的空黑色平底锅。",
                "gloss": "Wrong object (empty black pan).",
            },
        },
    },
]


@torch.no_grad()
def score_and_loto_probe(
    model,
    processor,
    text: str,
    img_idx: int,
    gallery_v_gpu: torch.Tensor,
    device: str,
) -> dict[str, Any]:
    tok = processor.tokenizer
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    low = text.lower()
    ids_list = tok(low, padding="max_length", max_length=64, truncation=True)["input_ids"]
    active_pos = [i for i, tid in enumerate(ids_list) if tid != pad_id and tid != eos_id]
    raw_toks = tok.convert_ids_to_tokens([ids_list[i] for i in active_pos])

    batch_ids = [ids_list]
    for p in active_pos:
        batch_ids.append(ids_list[:p] + ids_list[p + 1 :] + [pad_id])
    batch_t = torch.tensor(batch_ids, dtype=torch.long, device=device)
    t_out = model.text_model(input_ids=batch_t).pooler_output
    t_out = t_out / t_out.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    # Exact gallery score & rank for full text
    scores_all = (t_out[0:1] @ gallery_v_gpu.T).squeeze(0)  # [3600]
    gt_score = float(scores_all[img_idx].item())
    arange_g = torch.arange(gallery_v_gpu.shape[0], device=device)
    rank = int(((scores_all > gt_score) | ((scores_all == gt_score) & (arange_g < img_idx))).sum().item() + 1)

    # LOTO drops on the target image
    img_vec = gallery_v_gpu[img_idx]
    sims = (t_out @ img_vec.unsqueeze(1)).squeeze(1).cpu().numpy()
    tokens = []
    for k, p in enumerate(active_pos):
        tokens.append({
            "display": raw_toks[k].replace("▁", " "),
            "loto": round(float(sims[0] - sims[1 + k]), 5),
        })

    return {
        "text": text,
        "cosine": round(gt_score, 5),
        "rank": rank,
        "num_tokens": len(active_pos),
        "tokens": tokens,
    }


@torch.no_grad()
def visual_region_ablation(
    model,
    processor,
    image_id: str,
    local_lang: str,
    en_vec: torch.Tensor,
    loc_vec: torch.Tensor,
    latent_map_en: np.ndarray,
    latent_map_loc: np.ndarray,
    device: str,
) -> dict[str, Any]:
    """Compare removing Top-12.5% salient foreground vs removing Bottom-50% background vs Outer Border."""
    img = load_rgb_image(image_id)
    pv = processor(images=[img], return_tensors="pt")["pixel_values"].to(device)
    # Combined top saliency (union rank of EN and local latent IG)
    comb = 0.5 * (latent_map_en / max(np.abs(latent_map_en).max(), 1e-8) + latent_map_loc / max(np.abs(latent_map_loc).max(), 1e-8)).ravel()
    order = np.argsort(-comb)

    m_full = np.ones(256, dtype=np.float32)
    m_no_fg12 = np.ones(256, dtype=np.float32)
    m_no_fg12[order[:32]] = 0.0  # remove top 12.5% salient patches
    m_no_bg50 = np.zeros(256, dtype=np.float32)
    m_no_bg50[order[:128]] = 1.0  # keep ONLY top 50%, mask bottom 50% background
    gy, gx = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    m_no_border = ((gy >= 2) & (gy < 14) & (gx >= 2) & (gx < 14)).astype(np.float32).ravel()  # mask 44% outer border

    masks = torch.from_numpy(np.stack([m_full, m_no_fg12, m_no_bg50, m_no_border], axis=0)).to(device).view(4, 1, 16, 16)
    m_up = F.interpolate(masks, size=(256, 256), mode="nearest")
    x = pv * m_up  # gray fill = 0.0
    v = model.vision_model(pixel_values=x).pooler_output
    v = v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    s_en = (v @ en_vec.unsqueeze(1)).squeeze(1).cpu().numpy()
    s_loc = (v @ loc_vec.unsqueeze(1)).squeeze(1).cpu().numpy()

    return {
        "full": {"en": round(float(s_en[0]), 5), "local": round(float(s_loc[0]), 5)},
        "mask_top12_fg": {
            "en": round(float(s_en[1]), 5),
            "local": round(float(s_loc[1]), 5),
            "en_drop": round(float(s_en[0] - s_en[1]), 5),
            "local_drop": round(float(s_loc[0] - s_loc[1]), 5),
        },
        "mask_bottom50_bg": {
            "en": round(float(s_en[2]), 5),
            "local": round(float(s_loc[2]), 5),
            "en_drop": round(float(s_en[0] - s_en[2]), 5),
            "local_drop": round(float(s_loc[0] - s_loc[2]), 5),
        },
        "mask_outer_border": {
            "en": round(float(s_en[3]), 5),
            "local": round(float(s_loc[3]), 5),
            "en_drop": round(float(s_en[0] - s_en[3]), 5),
            "local_drop": round(float(s_loc[0] - s_loc[3]), 5),
        },
    }


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = load_xm3600()
    id_to_idx = {r["image/key"]: i for i, r in enumerate(rows)}
    gallery_v = np.load(RESULTS_DIR / "gallery_image_features.npy")
    gallery_v_gpu = torch.from_numpy(gallery_v).to(device)
    text_first = np.load(RESULTS_DIR / "text_first_features.npy").astype(np.float32)
    lang_to_idx = {l: i for i, l in enumerate(ALL_LANGS)}

    model, processor = load_model_and_processor(device=device, eager=False)

    results = []
    for spec in COUNTERFACTUAL_SPECS:
        img_id = spec["image_id"]
        img_idx = id_to_idx[img_id]
        loc = spec["local_lang"]

        orig_en_txt = rows[img_idx]["en"]["caption"][0]
        orig_loc_txt = rows[img_idx][loc]["caption"][0]

        conditions: dict[str, Any] = {
            "original": {
                "en": score_and_loto_probe(model, processor, orig_en_txt, img_idx, gallery_v_gpu, device),
                "local": score_and_loto_probe(model, processor, orig_loc_txt, img_idx, gallery_v_gpu, device),
                "gloss": "Original unmodified XM3600 captions.",
            }
        }
        for cond_name, cdict in spec["probes"].items():
            conditions[cond_name] = {
                "en": score_and_loto_probe(model, processor, cdict["en"], img_idx, gallery_v_gpu, device),
                "local": score_and_loto_probe(model, processor, cdict["local"], img_idx, gallery_v_gpu, device),
                "gloss": cdict["gloss"],
            }

        # Load latent_ig maps from microscope case if available
        case_file = RESULTS_DIR / "microscope_cases" / f"case_{img_id}.json"
        vis_ablation = None
        if case_file.exists():
            c_obj = json.load(case_file.open())
            m_en = np.array(c_obj["deep"]["en"]["maps"]["latent_ig"], dtype=np.float32)
            m_loc = np.array(c_obj["deep"][loc]["maps"]["latent_ig"], dtype=np.float32)
            en_v = torch.from_numpy(text_first[lang_to_idx["en"], img_idx]).to(device)
            loc_v = torch.from_numpy(text_first[lang_to_idx[loc], img_idx]).to(device)
            vis_ablation = visual_region_ablation(
                model, processor, img_id, loc, en_v, loc_v, m_en, m_loc, device
            )

        entry = {
            "image_id": img_id,
            "image_idx": img_idx,
            "title": spec["title"],
            "local_lang": loc,
            "local_lang_name": LANG_META[loc]["name"],
            "hypothesis": spec["hypothesis"],
            "conditions": conditions,
            "visual_ablation": vis_ablation,
        }
        results.append(entry)
        o_en, o_lo = conditions["original"]["en"], conditions["original"]["local"]
        s_en, s_lo = conditions["specific"]["en"], conditions["specific"]["local"]
        print(
            f"[04] {spec['title'][:42]:<42s} | Orig EN={o_en['cosine']:.4f}(r{o_en['rank']}) {loc.upper()}={o_lo['cosine']:.4f}(r{o_lo['rank']}) "
            f"-> Spec EN={s_en['cosine']:.4f}(r{s_en['rank']}) {loc.upper()}={s_lo['cosine']:.4f}(r{s_lo['rank']})",
            flush=True,
        )

    save_json(
        RESULTS_DIR / "counterfactual_probes.json",
        {
            "note": "Controlled text prompts are AI-assisted experimental probes kept strictly separate from original XM3600 captions.",
            "cases": results,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
    )
    print(f"[04] Done in {time.time() - t0:.1f}s! Saved counterfactual_probes.json.")


if __name__ == "__main__":
    main()
