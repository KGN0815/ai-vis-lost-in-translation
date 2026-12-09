# Phase I: How does the model behave?

Both pairs tested how caption language relates to SigLIP 2 similarity and
retrieval on XM3600. Matching locales had higher scores for 34 of 36 caption
languages under both pairs' measures.

## Analyses

- **AI-aided pair** — Klaus Niederberger (K12342339) and Markus Brunner (K12141831).
  They examined distractor-adjusted scores, retrieval errors, and caption content.
  [Notebook](ai-aided/Phase_I_Experiments.ipynb) and [setup instructions](ai-aided/README.md)
- **Human-only pair** — Jakob Schwarzmaier (K12325928) and William Johann Strouhal (K12240477).
  They compared cosine similarity and retrieval ranks and examined a Fairlady Z case.
  [Notebook](human-only/Phase1_non_ai_team.ipynb)

The separate FairFace audit from the midpoint video examined how the
demographic composition of retrieved portraits varied by query language.
[Phase I notebook, Appendix A](ai-aided/Phase_I_Experiments.ipynb)

## Dataset interpretation

Image locale is a sampling label. XM3600 sampled the Hindi subset globally,
and captions written independently across languages can describe different
details. Language, caption content, and image selection can all contribute
to the observed score differences. [XM3600 paper, sections 2.2–2.3](https://arxiv.org/abs/2205.12522)
