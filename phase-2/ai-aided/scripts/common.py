"""Shared constants, data loaders, model helpers, and math utilities for PRISM Phase II."""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
LOCAL_PHASE1_DIR = ROOT.parent / "phase1_single_notebook"
REPOSITORY_PHASE1_DIR = ROOT.parents[1] / "phase-1" / "human-only"
PHASE1_DIR = (
    LOCAL_PHASE1_DIR
    if (LOCAL_PHASE1_DIR / "Phase1_non_ai_team.ipynb").is_file()
    else REPOSITORY_PHASE1_DIR
)
DATA_DIR = Path(os.environ.get("XM3600_DATA_DIR", str(PHASE1_DIR / "data"))).expanduser()
IMAGES_DIR = DATA_DIR / "images"
CAPTIONS_GZ = DATA_DIR / "captions.jsonl.gz"
ATTRIBUTIONS_CSV = DATA_DIR / "image_attributions.csv"
PHASE1_NB = PHASE1_DIR / "Phase1_non_ai_team.ipynb"
PHASE1_NB_EXPECTED_SHA256 = (
    "2fecccf1947c2c0a9a11406b7331090893d03b9c58a5bf1068b7c957933a726a"
    if PHASE1_DIR == LOCAL_PHASE1_DIR
    else "d556d3c98b2042e113b64e16f83b6918f29b26ccbb1bb115c05a258acab04dbd"
)

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
OUTPUT_DIR = ROOT / "output"
DOCS_DIR = ROOT / "docs"

MODEL_ID = "google/siglip2-base-patch16-256"
MODEL_REV = "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab"
FAIRLADY_ID = "9e747c390b4ab847"
SEED = 20261125

DEEP_LANGS = ["en", "ja", "de", "fr", "es", "zh", "ar", "hi", "ru", "ko"]
RTL_LANGS = {"ar", "fa", "he"}

LANG_META: dict[str, dict[str, str]] = {
    "ar": {"name": "Arabic", "native": "العربية", "script": "Arabic", "dir": "rtl"},
    "bn": {"name": "Bengali", "native": "বাংলা", "script": "Indic", "dir": "ltr"},
    "cs": {"name": "Czech", "native": "Čeština", "script": "Latin", "dir": "ltr"},
    "da": {"name": "Danish", "native": "Dansk", "script": "Latin", "dir": "ltr"},
    "de": {"name": "German", "native": "Deutsch", "script": "Latin", "dir": "ltr"},
    "el": {"name": "Greek", "native": "Ελληνικά", "script": "Other", "dir": "ltr"},
    "en": {"name": "English", "native": "English", "script": "Latin", "dir": "ltr"},
    "es": {"name": "Spanish", "native": "Español", "script": "Latin", "dir": "ltr"},
    "fa": {"name": "Persian", "native": "فارسی", "script": "Arabic", "dir": "rtl"},
    "fi": {"name": "Finnish", "native": "Suomi", "script": "Latin", "dir": "ltr"},
    "fil": {"name": "Filipino", "native": "Filipino", "script": "Latin", "dir": "ltr"},
    "fr": {"name": "French", "native": "Français", "script": "Latin", "dir": "ltr"},
    "he": {"name": "Hebrew", "native": "עברית", "script": "Other", "dir": "rtl"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "script": "Indic", "dir": "ltr"},
    "hr": {"name": "Croatian", "native": "Hrvatski", "script": "Latin", "dir": "ltr"},
    "hu": {"name": "Hungarian", "native": "Magyar", "script": "Latin", "dir": "ltr"},
    "id": {"name": "Indonesian", "native": "Indonesia", "script": "Latin", "dir": "ltr"},
    "it": {"name": "Italian", "native": "Italiano", "script": "Latin", "dir": "ltr"},
    "ja": {"name": "Japanese", "native": "日本語", "script": "CJK", "dir": "ltr"},
    "ko": {"name": "Korean", "native": "한국어", "script": "CJK", "dir": "ltr"},
    "mi": {"name": "Māori", "native": "Te Reo Māori", "script": "Latin", "dir": "ltr"},
    "nl": {"name": "Dutch", "native": "Nederlands", "script": "Latin", "dir": "ltr"},
    "no": {"name": "Norwegian", "native": "Norsk", "script": "Latin", "dir": "ltr"},
    "pl": {"name": "Polish", "native": "Polski", "script": "Latin", "dir": "ltr"},
    "pt": {"name": "Portuguese", "native": "Português", "script": "Latin", "dir": "ltr"},
    "quz": {"name": "Cusco Quechua", "native": "Runasimi", "script": "Latin", "dir": "ltr"},
    "ro": {"name": "Romanian", "native": "Română", "script": "Latin", "dir": "ltr"},
    "ru": {"name": "Russian", "native": "Русский", "script": "Cyrillic", "dir": "ltr"},
    "sv": {"name": "Swedish", "native": "Svenska", "script": "Latin", "dir": "ltr"},
    "sw": {"name": "Swahili", "native": "Kiswahili", "script": "Latin", "dir": "ltr"},
    "te": {"name": "Telugu", "native": "తెలుగు", "script": "Indic", "dir": "ltr"},
    "th": {"name": "Thai", "native": "ไทย", "script": "Other", "dir": "ltr"},
    "tr": {"name": "Turkish", "native": "Türkçe", "script": "Latin", "dir": "ltr"},
    "uk": {"name": "Ukrainian", "native": "Українська", "script": "Cyrillic", "dir": "ltr"},
    "vi": {"name": "Vietnamese", "native": "Tiếng Việt", "script": "Latin", "dir": "ltr"},
    "zh": {"name": "Chinese", "native": "中文", "script": "CJK", "dir": "ltr"},
}

SCRIPT_COLORS = {
    "Latin": "#60a5fa",
    "CJK": "#2dd4bf",
    "Arabic": "#f59e0b",
    "Cyrillic": "#a78bfa",
    "Indic": "#fb7185",
    "Other": "#94a3b8",
}

ALL_LANGS = sorted(LANG_META.keys())


def load_xm3600() -> list[dict[str, Any]]:
    """Load XM3600 records sorted deterministically by image/key (exact Phase I order)."""
    rows: list[dict[str, Any]] = []
    with gzip.open(CAPTIONS_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    rows.sort(key=lambda r: r["image/key"])
    return rows


def load_attributions() -> dict[str, dict[str, str]]:
    """Load image author/license/URL metadata keyed by image ID."""
    meta: dict[str, dict[str, str]] = {}
    if not ATTRIBUTIONS_CSV.exists():
        return meta
    with ATTRIBUTIONS_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = row.get("ImageID") or row.get("image_id") or row.get("image/key") or ""
            if img_id:
                meta[img_id] = {
                    "author": row.get("Author") or row.get("author") or "Unknown",
                    "license": row.get("License") or row.get("license") or "",
                    "url": row.get("OriginalLandingURL") or row.get("OriginalURL") or row.get("url") or "",
                    "title": row.get("Title") or row.get("title") or "",
                }
    return meta


def load_model_and_processor(
    device: str = "cuda", eager: bool = True
) -> tuple[Any, Any]:
    """Load pinned SigLIP 2 checkpoint strictly from local cache."""
    kwargs: dict[str, Any] = {"revision": MODEL_REV, "local_files_only": True}
    if eager:
        kwargs["attn_implementation"] = "eager"
    model = AutoModel.from_pretrained(MODEL_ID, **kwargs).to(device).eval()
    if eager:
        model.config._attn_implementation = "eager"
        model.text_model.config._attn_implementation = "eager"
        model.vision_model.config._attn_implementation = "eager"
        for layer in model.text_model.encoder.layers:
            layer.self_attn.config._attn_implementation = "eager"
        for layer in model.vision_model.encoder.layers:
            layer.self_attn.config._attn_implementation = "eager"
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, revision=MODEL_REV, use_fast=False, local_files_only=True
    )
    return model, processor


def load_rgb_image(image_id: str) -> Image.Image:
    return Image.open(IMAGES_DIR / f"{image_id}.jpg").convert("RGB")


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks (1-based) in pure NumPy."""
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def pearsonr_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    xm = x - x.mean()
    ym = y - y.mean()
    denom = math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym)))
    if denom <= 1e-15:
        return 0.0
    return float(np.dot(xm, ym) / denom)


def spearmanr_np(x: np.ndarray, y: np.ndarray) -> float:
    rx = rankdata_average(x)
    ry = rankdata_average(y)
    return pearsonr_np(rx, ry)


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Unbiased-style centered linear CKA between [N, D1] and [N, D2]."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.sum((Xc.T @ Yc) ** 2))
    hsic_xx = float(np.sum((Xc.T @ Xc) ** 2))
    hsic_yy = float(np.sum((Yc.T @ Yc) ** 2))
    denom = math.sqrt(max(hsic_xx * hsic_yy, 1e-18))
    return hsic_xy / denom


def pca_project(X: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered PCA returning (coords [N, k], explained_variance_ratio [k], components [k, D])."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S**2
    evr = var[:k] / max(float(var.sum()), 1e-18)
    coords = U[:, :k] * S[:k]
    return coords, evr, Vt[:k]


def procrustes_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal Procrustes: rotate/reflect source [N, d] to best match target [N, d]."""
    s0 = source - source.mean(axis=0, keepdims=True)
    t0 = target - target.mean(axis=0, keepdims=True)
    s_norm = math.sqrt(float(np.sum(s0**2))) or 1.0
    t_norm = math.sqrt(float(np.sum(t0**2))) or 1.0
    M = (s0 / s_norm).T @ (t0 / t_norm)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return s0 @ R


def gaussian_blur_tensor(x: torch.Tensor, sigma: float = 12.0, kernel_size: int = 31) -> torch.Tensor:
    """Apply exact separable 2D Gaussian blur to [B, C, H, W] tensor on any device."""
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    c = x.shape[1]
    pad = kernel_size // 2
    g_h = g.view(1, 1, 1, kernel_size).expand(c, 1, 1, kernel_size)
    g_v = g.view(1, 1, kernel_size, 1).expand(c, 1, kernel_size, 1)
    y = F.pad(x, (pad, pad, 0, 0), mode="reflect")
    y = F.conv2d(y, g_h, groups=c)
    y = F.pad(y, (0, 0, pad, pad), mode="reflect")
    y = F.conv2d(y, g_v, groups=c)
    return y


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
