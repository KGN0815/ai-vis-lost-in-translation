"""Compile all measured PRISM Phase II data + embedded images into the 100% offline,
self-contained interactive observatory: output/SigLIP_Prism.html, plus output/image_attributions.csv.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image

from common import (
    ALL_LANGS,
    DEEP_LANGS,
    LANG_META,
    OUTPUT_DIR,
    RESULTS_DIR,
    SCRIPT_COLORS,
    load_rgb_image,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
TEMPLATE_HTML = SCRIPTS_DIR / "prism_template.html"


def img_to_data_uri(image_id: str, size: tuple[int, int], quality: int = 82) -> str:
    im = load_rgb_image(image_id).resize(size, Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def round_nested(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [round_nested(x, digits) for x in obj]
    if isinstance(obj, dict):
        return {k: round_nested(v, digits) for k, v in obj.items()}
    return obj


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    landscape = json.load((RESULTS_DIR / "landscape_summary.json").open())
    layers = json.load((RESULTS_DIR / "layer_trajectory.json").open())
    circuits = json.load((RESULTS_DIR / "circuits_and_registers.json").open())
    microscope = json.load((RESULTS_DIR / "microscope_summary.json").open())
    counterfactuals = json.load((RESULTS_DIR / "counterfactual_probes.json").open())
    cohort = json.load((RESULTS_DIR / "cohort.json").open())

    cases_dir = RESULTS_DIR / "microscope_cases"
    cases = []
    cohort_images: dict[str, str] = {}
    confuser_ids: set[str] = set()

    for item in cohort:
        img_id = item["image_id"]
        c_full = json.load((cases_dir / f"case_{img_id}.json").open())
        # Compact case payload for explorer (strip per-case full curves already aggregated in summary)
        compact_deep = {}
        for l in DEEP_LANGS:
            d = c_full["deep"][l]
            for nb in d["top5"]:
                confuser_ids.add(nb["image_id"])
            compact_deep[l] = {
                "caption": d["caption"],
                "cosine": d["cosine"],
                "rank": d["rank"],
                "maps": round_nested(d["maps"], 4),
                "quality": d["quality"],
                "tokens": d["tokens"],
                "top5": d["top5"],
            }
        cases.append({
            "image_idx": c_full["image_idx"],
            "image_id": img_id,
            "locale": c_full["locale"],
            "group": c_full["group"],
            "tag": c_full["tag"],
            "focus_langs": c_full.get("focus_langs"),
            "attribution": c_full["attribution"],
            "all36": [
                {"code": x["code"], "caption": x["caption"], "cosine": x["cosine"], "rank": x["rank"]}
                for x in c_full["all36"]
            ],
            "deep": compact_deep,
            "token_grounding": round_nested(c_full.get("token_grounding", {}), 4),
        })
        # Exact full-frame bilinear resize matching SigLIP 2's 256x256 input geometry!
        cohort_images[img_id] = img_to_data_uri(img_id, (320, 320), quality=82)

    # Deduplicated thumbnails for Top-5 Visual Confusers
    confuser_thumbs: dict[str, str] = {}
    for cid in sorted(confuser_ids):
        if cid in cohort_images:
            continue
        confuser_thumbs[cid] = img_to_data_uri(cid, (128, 96), quality=74)

    print(
        f"[06] Embedded {len(cohort_images)} cohort images (320x320) + "
        f"{len(confuser_thumbs)} unique visual confuser thumbnails (128x96)."
    )

    # Write output/image_attributions.csv for full CC provenance compliance
    attr_csv = OUTPUT_DIR / "image_attributions.csv"
    with attr_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "locale", "group", "author", "license", "url"])
        for c in cases:
            a = c["attribution"]
            w.writerow([c["image_id"], c["locale"], c["group"], a.get("author", ""), a.get("license", ""), a.get("url", "")])

    payload = {
        "meta": {
            "all_langs": ALL_LANGS,
            "deep_langs": DEEP_LANGS,
            "lang_meta": LANG_META,
            "script_colors": SCRIPT_COLORS,
        },
        "landscape": landscape,
        "layers": layers,
        "circuits": circuits,
        "microscope": microscope,
        "counterfactuals": counterfactuals,
        "cases": cases,
        "images": cohort_images,
        "confuserThumbs": confuser_thumbs,
    }

    template = TEMPLATE_HTML.read_text(encoding="utf-8")
    raw_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</script>", "<\\/script>")
    assert "/*__PRISM_DATA__*/" in template
    html = template.replace("/*__PRISM_DATA__*/", raw_json)

    out_path = OUTPUT_DIR / "SigLIP_Prism.html"
    out_path.write_text(html, encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[06] Built {out_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
