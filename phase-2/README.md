# Phase II: What did the model learn?

Both pairs followed up on the XM3600 matching-locale advantage and the
Fairlady Z example. The FairFace audit remains an exploratory Phase I study.
[Phase I notebook, Appendix A](../phase-1/ai-aided/Phase_I_Experiments.ipynb)

## Analyses

- **Human-only pair** — Klaus Niederberger (K12342339) and Markus Brunner (K12141831).
  The pair used vision-layer readouts, caption rewrites, and feed-forward
  ablations. Removing the car name or ablating the final vision block erased
  the Japanese lead on the Fairlady Z. Ablation barely changed the average gap
  across 350 images.
  [Notebook](human-only/phase2_circuits.ipynb)
- **AI-aided pair** — Jakob Schwarzmaier (K12325928) and William Johann Strouhal (K12240477).
  The pair probed text and vision layers and benchmarked Integrated Gradients,
  Chefer-MAP, and grid LIME.
  Text centering reduced the matching-locale cosine gap by 87% and improved mean
  Recall@1 by 2.98 percentage points on held-out images.
  [Notebook](ai-aided/Phase2_SigLIP_Prism.ipynb) and [interactive research note](ai-aided/output/SigLIP_Prism_Research_Note.html)

## Reproduce the results

Run each notebook from its own directory using the
[shared Python environment](../README.md#run-the-notebooks-in-vs-code).
The human-only run needs `data/captions.jsonl` and `data/images/`.
The AI-aided notebook uses checked-in results. To rebuild them, follow the
[full regeneration steps](ai-aided/docs/ANALYSIS_PLAN.md#regenerate-the-ai-aided-results).

To validate the saved results from the repository root, run

```bash
uv run python phase-2/ai-aided/scripts/08_validate.py
```

[Final slide deck (PDF)](../final-presentation/Lost-in-Translation.pdf) and
[GenAI reflection](../ai_reflection_midpoint.md#phase-ii)
