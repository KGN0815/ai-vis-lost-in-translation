# PRISM Phase II — Findings and limits

## 1. Text and image centroid offsets account for most of the average matching-locale gap

Across all 3,600 XM3600 images and 36 languages, language $L$'s text-centroid offset $(\mu_{T,L} - \bar{\mu}_T)$ points in a similar direction to locale $L$'s image-centroid offset $(\mu_{V,L} - \bar{\mu}_V)$ in **35/36 languages** (**34/36** when fitted and tested on disjoint 1,800/1,800 image splits; mean diagonal cosine `+0.2176`, off-diagonal `−0.0058`). The dot product of the two offsets averages `+0.01065`, compared with the observed mean gap of `+0.01325`. This ratio of means is **80.4%**. Across languages the two quantities correlate at Pearson $r = 0.8793$ ($r^2 = 0.77$; cross-validated $r = 0.8617$). Hindi is the only negative diagonal (`cos = −0.0592`), consistent with XM3600's global sampling of Hindi images. French is near zero (`+0.0033`).

## 2. Removing language offsets on held-out images reduces the gap and improves retrieval

Offsets were fitted on 1,800 images and tested on the other 1,800 against the full 3,600-image gallery:

- **Language-offset centering ($\alpha = 0 \to 1$):** The matching-locale gap falls by **87%** (`+0.01224 → +0.00155`). Because this subtracts the same offset measured in Finding 1, the reduction largely confirms that finding rather than testing it independently. The more informative result is retrieval: mean 36-language Recall@1 rises from **39.85% to 42.83%** (+2.98 points). Japanese Recall@1 rises from 37.72% to 42.78% at $\alpha = 1$ (+5.06 points). Its maximum of 43.39% at $\alpha = 0.75$ was picked after seeing the held-out results.
- **Removing the 35-dimensional language subspace:** The gap falls by **91%** (`+0.01224 → +0.00114`; positive languages `33/36 → 19/36`) while Recall@1 still rises (`39.85% → 40.91%`).
- **Variance decomposition:** Language identity accounts for **21.82%** of the variance in the `3,600 × 36 × 768` normalized text embeddings, compared with **25.53%** for shared image content.

## 3. Retrieval differences between languages correlate with embedding concentration and tokenization

Across the 36 languages, within-language embedding anisotropy correlates with Recall@1 at **$\rho = -0.9274$** (modality gap $\rho = -0.7992$). SentencePiece tokens per word correlate at **$\rho = -0.6284$**. These are correlations across 36 languages. Both quantities may reflect how well each language is covered in training rather than cause the retrieval gap. The matching-locale difference in mean token IDF correlates at only **$\rho = -0.0368$** with the locale cosine gap, so rare words do not explain the 34/36 pattern on average.

## 4. Retrieval emerges before the locale gap in both encoders

- **Text encoder (`L0 → L12`):** SigLIP 2 pools from the last position (`<pad>`, position 63). A linear language-ID probe at that position is at chance at L0 (`2.8%`), reaches **`96.3%`** after L1 (where `75.4%` of its attention goes to content tokens) and is **`97.3%`** at L12. Retrieval and most of the matching-locale gap appear in **text layers L10–L12**.
- **Vision encoder (`L0 → L12`):** Reading out each layer through the final pooling head, 360-way Recall@1 reaches **`51.9%`** by **L9** while the matching-locale gap is near zero (`Δ = −0.0006`). On the Fairlady Z, **English leads Japanese at L9 (`0.0418` vs `0.0245`)**, and Japanese leads by `+0.054` at L12 (`0.1826` vs `0.1287`). The human-only pair found the same pattern with separate code.

## 5. Single-block mean ablations

Each of the 24 text and 24 vision blocks was mean-ablated individually, and the results were compared with a linear direct logit attribution (DLA):

- **Text attention L10:** Ablating it removes **47%** of the matching-locale gap (`+0.00517`; linear DLA estimate `+0.00539`) while Recall@1 rises by `+0.73` points. This block contributes to the gap, but other blocks also contribute.
- **Vision MLP L12 and the Fairlady Z:** Ablating it removes **104%** of the Fairlady Z `JA − EN` gap (`+0.0559`, leaving `−0.0020`) and **45%** of the average matching-locale gap. This is not specific to this block or this image. Ablating vision attention L2, L3 or L4 reduces the Fairlady Z gap by as much or more (`0.095`, `0.056`, `0.061`), although L2 and L4 also reduce Recall@1 much more. The human-only pair found that about 4% of 350 images lose more of their paired gap under the same L12 ablation. We therefore do not describe L12 as a dedicated memory for the car.
- **Early and late blocks:** Ablating text attention L1 (`−62.0` points Recall@1) or vision MLP L1 (`−43.4` points) almost removes retrieval. Ablating vision attention L10, L11 or L12 improves 360-way Recall@1 by `+1.7` to `+2.3` points.

## 6. High-norm border patches attract pooling attention without being needed for retrieval

At vision layer L12, a few border patches have very large L2 norms before the final LayerNorm (maximum **`877.1`**, median **`49.5`**, `17.7×`). Across 360 images, **16 fixed border positions (`6.25%` of the image)** receive **`40.7%`** of the attention in the final pooling head. They also receive `11.9–15.5%` of the Latent IG and Chefer-MAP attribution, compared with `4.0%` for Pixel IG. Masking the 32 highest-norm patches inside the pooling head removes **`46.5%`** of its attention and changes 360-way Recall@1 from `62.20%` to `63.09%` (`+0.89` points, `+1.10` points above masking random patches). No confidence interval was computed for this difference. The result suggests these patches behave like attention sinks rather than storing object information, but it does not prove it.

## 7. Comparing attribution methods (n = 360 random targets)

- **Completeness:** All `360/360` Pixel IG maps satisfy `|residual| ≤ 0.002` (max `0.001971`). All Latent Patch IG maps have zero residual.
- **Deletion and insertion with blur fill (gain over random masks):** Grid LIME scores best on both measures (`+0.01975` / `+0.02935`), followed by Chefer-MAP (`+0.01246` / `+0.01560`), Latent Patch IG (`+0.01208` / `+0.01493`) and Pixel IG (`+0.00896` / `+0.01620`). The two internal methods beat Pixel IG on deletion but not on insertion. Grid LIME uses a coarser 8×8 grid than the other methods' 16×16 maps, which may affect these scores.
- **Limits:** For `141/360` targets, Grid LIME's local model has held-out $R^2 < 0.50$ (median `0.573`). Pixel IG maps with gray and blur baselines correlate at a median of only $\rho = 0.306$.

## 8. Single-image caption rewrites show how much wording matters

The average matching-locale gap follows the centroid offsets (Finding 1), but individual results often depend on wording, spelling or visible text. Naming the `"white Nissan Fairlady Z"` raises the first English caption from `0.1404` to `0.2146`, above Japanese (`0.1824`). The human-only pair found the same reversal. Adding the bumper text `"BTA"` raises an English caption from `0.0916` (rank 13) to `0.2539` (rank 1). Correcting the French `"Bete"` to `"bette à carde"` moves the intended image from rank 57 to rank 4. A shorter Hindi caption moves from rank 803 to rank 15 (`0.0461 → 0.0992`) but still trails English (`0.1796`, rank 1). These rewrites are AI-assisted probes and are kept separate from the original dataset captions.
