# PRISM Phase II — Scientific Analysis Plan & Protocol

**Research Question:** *What did SigLIP 2 learn inside its 12+12 transformer layers, attention-pooling head, tokenizer, and 768-d embedding space that produces both the 34/36 matching-locale advantage and massive cross-lingual retrieval disparities?*

## 1. Anchored Model, Dataset & Provenance
- **Model:** `google/siglip2-base-patch16-256`, pinned revision `3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab` (`eval()` mode, float32 inference, no fine-tuning or weight modification).
- **Dataset:** Complete XM3600 (default path `phase-1/human-only/data/`): 3,600 images (100 per locale across 36 locales) × 36 caption languages = **261,375 original captions**, sorted deterministically by `image/key`.
- **Phase I Preservation:** The validator checks the checksum of `phase-1/human-only/Phase1_non_ai_team.ipynb`. Its exact Fairlady Z scores (`en=0.1287 [ranks 1, 5]`, `ja=0.1826 [ranks 1, 1]`) and `34/36` positive locale count are independently reproduced before mechanistic probing.

## 2. Competing Hypotheses Tested
- **H1 (Lexical Specificity & Tokenizer Tax):** Do matching-locale captions use rarer corpus-specific tokens (higher mean/max IDF), and does Gemma 256k SentencePiece subword fertility predict Recall@1?
- **H2 (Multilingual Cone Geometry & Cross-Modal Centroid Alignment):** Do language text centroids tilt geometrically toward matching visual-locale centroids, and does held-out causal removal of that linear offset eliminate the bias?
- **H3 (Layer-Wise Emergence & Spatial/Token Grounding):** At which Text/Vision transformer layers do language identity, generic visual semantics, and locale coupling emerge, and do languages ground on distinct visual patches and caption tokens?
- **H4 (Block-Level Causal Circuits & Emergent ViT Register Sinks):** Can exact causal mean-ablation across all 48 `ATTN`/`MLP` sub-blocks isolate dedicated locale-shortcut and entity-memory circuits (converging with exact linearized Direct Logit Attribution), and do SigLIP 2's emergent high-norm ViT border patches carry semantic content or act as disposable softmax attention sinks inside the MAP pooling head?

## 3. Six Complementary XAI & Mechanistic Techniques
1. **Full-Dataset Representation Geometry & Held-Out Causal Interventions (`01_full_landscape.py`):** Exact two-way variance decomposition (`3,600 × 36 × 768`), closed-form $O(N)$ cone anisotropy, modality gap, strictly cross-validated (1,800 fit / 1,800 disjoint test) cross-modal centroid alignment, language-offset centering ($\alpha \in [0, 1]$), and top-$k$ language subspace projection removal ($k \in \{0..35\}$).
2. **12+12 Layer Mechanistic Trajectory & 12-Head MAP Probe Anatomy (`02_layer_trajectory.py`):** Stratified 360-image × 36-language corpus (180 train / 180 held-out test). Closed-form L2 language-ID probes (L0–L12), True SigLIP Logit Lens (Text & Vision), pooling-token content attention share, Procrustes-aligned 36-language trajectories, and 12-head MAP vision pooling characterization.
3. **48-Block Causal Circuits & Register-Sink MAP Knock-Out (`02b_circuit_and_registers.py`):** Exact causal mean-ablation of all 48 individual `Text`/`Vision` `ATTN` & `MLP` sub-blocks (`360 × 36 = 12,960` captions) cross-checked against exact linearized **Direct Logit Attribution (DLA)** through `final_layernorm` + `head`, plus discovery of emergent `17.7×` L2-norm ViT border register patches (`k = 0..32` causal MAP-key knock-out vs. 30-seed random same-size masks).
4. **White-Box ViT Spatial XAI (`03_microscope_xai.py`):** Native `16×16` **Latent Patch IG** (32-step Gauss-Legendre through `vision_model.head`) and **Chefer-MAP Transformer Attention Relevancy** (gradient-weighted self-attention rollout through all 12 ViT blocks contracted with gradient-weighted 12-head MAP probe attention).
5. **Input-Space & Perturbation Spatial XAI (`03_microscope_xai.py`):** Adaptive Gauss-Legendre **Pixel IG** (`16×16` native ViT patch aggregation, refined up to 2,048 steps until `|residual| ≤ 0.002` on 100% of targets, plus blur-baseline sensitivity checks) and **Grid LIME** (`8×8` weighted ridge surrogate with 512 masks, independent 2nd-seed stability $\rho$, and 128-mask held-out $R^2$).
6. **Text-Side Token Attribution & Cross-Modal Grounding (`03_microscope_xai.py`, `04_counterfactual_probes.py`):** Exact Leave-One-Token-Out (LOTO) occlusion + Embedding Grad×Input on all 480 captions; Token-Conditioned `16×16` Visual Grounding Maps ($\Delta M_k$) on all 12 Spotlight cases; and 8 controlled multi-cultural text/visual counterfactual probes.

## 4. Sampling Hygiene & Falsification Controls
- **Strict Separation of Unbiased vs Diagnostic Cohorts:** All aggregate XAI quality, agreement, and faithfulness statistics are computed strictly over the **36 unbiased random-locale images** (1 per locale, seed `20261111`, excluding Fairlady Z) × 10 deep languages = **360 targets**. The **12 Spotlight cases** (selected via explicit quantitative criteria such as Fairlady Z, JA reversal, FR/HI negative counterexamples, Russian OCR) are labeled clearly and excluded from population summaries.
- **Faithfulness Benchmark:** Full 7-point progressive Deletion & Insertion curves (`0% → 37.5%` area) evaluated under **both Blur and Gray fills** against 12 random same-area masks per step, avoiding single-point or gray-only evaluation bias.

## Regenerate the AI-aided results

Use the [shared Python environment](../../../README.md#run-the-notebooks-in-vs-code).

Put `captions.jsonl.gz`, `image_attributions.csv`, and `images/<image-key>.jpg`
under `phase-1/human-only/data/` or set `XM3600_DATA_DIR` to an existing XM3600
directory with that layout. The inference scripts load the checkpoint and
processor from the local Hugging Face cache. The following command downloads
the pinned revision into that cache.

```bash
uv run python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    "google/siglip2-base-patch16-256",
    revision="3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab",
)
PY
```

Run the scripts below from the repository root in order. Script `02b` reads
the attribution maps from `03`. Script `03` reuses existing case JSON files.
To regenerate those maps, move `phase-2/ai-aided/results/microscope_cases/`
out of a separate checkout before running `03`.

```bash
uv run python phase-2/ai-aided/scripts/01_full_landscape.py
uv run python phase-2/ai-aided/scripts/02_layer_trajectory.py
uv run python phase-2/ai-aided/scripts/03_microscope_xai.py
uv run python phase-2/ai-aided/scripts/02b_circuit_and_registers.py
uv run python phase-2/ai-aided/scripts/04_counterfactual_probes.py
uv run python phase-2/ai-aided/scripts/05_build_figures.py
uv run python phase-2/ai-aided/scripts/06_build_explorer.py
uv run python phase-2/ai-aided/scripts/build_research_note.py
```

If Figure 4 reports missing Japanese glyphs, point `JA_FONT_PATH` in
`05_build_figures.py` to a Japanese font on your system and rerun that script.
