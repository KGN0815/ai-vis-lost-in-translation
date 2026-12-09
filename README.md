# AI-Vis: Lost in Translation

## Project details

- **Task:** Investigate how caption language and image locale relate to SigLIP 2's image-text similarity and retrieval results.
- **Model:** [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256), a pretrained SigLIP 2 vision-language embedding model.
- **Dataset:** [Crossmodal 3600 (XM3600)](https://google.github.io/crossmodal-3600/), with 3,600 images and human-written captions in 36 languages.
- **Dataset for the additional experiment:** [FairFace](https://github.com/joojs/fairface), with 448 adult portraits for a separate multilingual retrieval audit (CC BY 4.0).
- **Repository:** [KGN0815/ai-vis-lost-in-translation](https://github.com/KGN0815/ai-vis-lost-in-translation)
- **Team members:** [team-info.json](team-info.json)
- **Workload:** [workload.json](workload.json), with equal contribution shares of 0.25 (25%) per member.

## Run the notebooks in VS Code

From the repository root, run `uv sync` to create the shared `.venv`. The
environment uses the CPU build of PyTorch on Linux and Windows. Open the
repository in VS Code with the Python and Jupyter extensions installed. In each
notebook, choose **Select Kernel → Python Environments** and select the root
`.venv` (`.venv/bin/python` on macOS and Linux, `.venv\Scripts\python.exe` on
Windows).

The AI-aided notebooks can read their checked-in results. To rerun the
human-only experiments, place the XM3600 files under each notebook's `data/`
directory or link them there from an existing copy. Both expect an `images/` folder.
Phase I reads `captions.jsonl.gz` and `image_attributions.csv`, and Phase II
reads the uncompressed `captions.jsonl`. The first inference run also needs
access to the SigLIP 2 checkpoint.

## Summary

Both pairs investigated the relationship between caption language and image
locale on XM3600, using all 3,600 images and 261,375 captions in 36 languages.

- **Phase I:** Captions in 34 of 36 languages scored higher on images from
  their matching locale. The AI-aided pair found a 9.86 percentage point
  Recall@1 advantage on matching locales (global permutation p = 0.0002). This
  is an association. Caption content and image selection can also contribute.
  [AI-aided notebook](phase-1/ai-aided/Phase_I_Experiments.ipynb) ·
  [Human-only notebook](phase-1/human-only/Phase1_non_ai_team.ipynb)
- **Phase II:** Both pairs found that retrieval emerges in the vision encoder
  before the matching-locale gap appears in the last layers. Naming the car in
  both languages reversed the Japanese lead on the Fairlady Z photo. On
  held-out images, removing each language's mean text offset reduced the
  matching-locale gap by 87% and raised Recall@1 by 2.98 percentage points.
  [AI-aided results](phase-2/ai-aided/) ·
  [Human-only notebook](phase-2/human-only/phase2_circuits.ipynb)

The AI-generated English-to-German translations in the Phase I pilot (72 images)
were not independently reviewed, so that pilot is treated as exploratory.
Supporting code and the optional Dash explorer are in
`phase-1/ai-aided/implementation/`.
See the [setup instructions](phase-1/ai-aided/README.md) to run them.

## Phase I extension: FairFace

The midpoint video included an exploratory audit of whether neutral person
queries in different languages retrieve different groups of portraits. The
AI-aided pair ran queries in six languages against the same balanced pool of
448 FairFace portraits and compared the shares of FairFace's supplied race
labels among the top results.

The shares varied across the queries in this pool. The translated prompts
were not independently reviewed, and the results describe this candidate pool.
Phase II followed the original XM3600 investigation into caption language
and image locale. [Phase I notebook, Appendix A](phase-1/ai-aided/Phase_I_Experiments.ipynb)

## Research questions

1. **Phase I:** Does a caption's language match the image's locale, and does
   that improve SigLIP 2's similarity score? Examine a 36 × 36
   language-by-locale heatmap, compare matched and mismatched locales with
   uncertainty and a permutation test, and inspect concrete examples.
2. **Phase II:** Where do the XM3600 score differences emerge inside SigLIP 2,
   and how much do they depend on caption wording? Use layer-wise probes,
   interventions on model representations, attribution maps, and caption controls.

Use **image locale** for the dataset's sampling label. Caveats about locale
and caption content are documented in the [Phase I plan](phase-1/README.md).

See the [Phase I](phase-1/README.md) and [Phase II](phase-2/README.md) overviews
for the methods and findings.

## Repository structure

```text
phase-1/                    # How does the model behave?
├── ai-aided/
└── human-only/
phase-2/                    # What did the model learn?
├── ai-aided/
└── human-only/
final-presentation/         # Joint slide deck (PDF)
ai-interactions/            # GenAI interaction records for both phases
ai_reflection_midpoint.md   # GenAI reflection for both phases
README.md                   # Task, model(s), dataset(s), and project overview
team-info.json              # Group members
workload.json               # Contribution shares
```

Each pair's work is stored in its phase and role folder. The pairs share a task,
model and starting question, then investigate separately. They switch AI-aided
and human-only roles after Phase I. Membership is listed in each phase's README.

The [AI interaction records](ai-interactions/) and
[GenAI reflection](ai_reflection_midpoint.md) document AI use and compare the
pairs' work across both phases. The final recording is hosted separately from
the [joint slide deck (PDF)](final-presentation/Lost-in-Translation.pdf).

See [GeneralInformation.md](GeneralInformation.md) for assignment requirements.
