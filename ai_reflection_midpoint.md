# GenAI reflection

## Phase I

| AI-aided pair: first name | Last name | Student ID |
| --- | --- | --- |
| Klaus | Niederberger | K12342339 |
| Markus | Brunner | K12141831 |

### How AI influenced the work

We used Claude and Codex to discuss the analysis, write and debug code, and
check the results. Two suggestions shaped the XM3600 investigation: comparing
the similarity to the intended image with the average similarity to other images,
and removing language and locale means from the heatmap. We adopted both,
chose the final views, and checked the suggested cultural groupings against
their source. Some group assignments needed correction.

The work grew from the heatmap into retrieval examples, uncertainty estimates
and a pilot translating English captions into German. We later added the
FairFace audit as a separate experiment using the same model. It asks how query language
changes the portraits retrieved from a fixed pool, while the original
investigation asks about caption language and image locale on XM3600.
Both sets of AI-generated translations still need independent review.

### Comparison with the human-only pair

The human-only notebook used the same model and dataset, cosine similarity,
retrieval rank, a heatmap normalized by language, and a concrete Japanese car example.
It reported higher cosine for matching locales in 34 of 36 languages. The AI-aided
analysis likewise found positive margin differences for matching locales in 34 of 36
languages, but the two measures differ and their numerical estimates should not
be treated as interchangeable. The AI-aided work added more controls and
interactive views. We did not record either pair's time or verification effort
consistently, so we cannot tell how much AI changed the time needed.

### Team communication

One of our main lessons from Phase I is that we need more discussion before
implementation. AI makes it easy to turn a new idea into code and results
quickly, before everyone has had time to discuss the direction. We would have
benefited from agreeing more clearly on the main question, priorities and
which experiments were additions to the original work.

For Phase II, we would discuss changes of direction with the whole team before
expanding the work. Each pair should still develop its own analysis while
keeping everyone informed about what it is testing and why. We need to give
those conversations time, even when the code is quick to write.

### Failures and practices

The code and its checks both needed review. The GPU setup initially failed
because of the OpenCL configuration, a dashboard issue appeared during a live
view check, and a hand-calculated test expectation was wrong. We checked model
settings and sources, compared GPU output with a CPU reference, recomputed
sample scores, ran tests and inspected the visualizations.

For future work, independently review the pilot and audit translations, inspect
semantic retrieval errors, and compare the pairs' effort and confidence directly.
The [interaction record](ai-interactions/phase-1-ai-aided.md) summarizes the
influential decisions and checks.

## Phase II

| AI-aided pair (first name) | Last name | Student ID |
| --- | --- | --- |
| Jakob | Schwarzmaier | K12325928 |
| William Johann | Strouhal | K12240477 |

### Questions, visualizations, and findings

After switching roles, we investigated the higher similarity scores for
captions from matching locales and the Japanese captions' advantage on the
Fairlady Z photo. The human-only pair used layer-by-layer line charts to
compare that photo with 350 images outside the English locale. At the
final vision layer, Japanese led on the car photo while English led slightly
on average across the 350 images. Removing the car name erased the Japanese
lead on that photo. Replacing the final layer's feed-forward output with its
mean also closed the gap on the car photo, with little change in the average
gap. [Human-only notebook](phase-2/human-only/phase2_circuits.ipynb)

The AI-aided pair explored text and vision layers, embedding geometry, and
several attribution methods. The interactive research note let readers compare
attribution maps for the same photo and caption. The team focused the final
presentation on a smaller set of results, including the text-centering
experiment. Removing the fitted language offsets reduced the matching-locale
cosine gap by 87% and improved Recall@1 by 2.98 percentage points on held-out
images. Both pairs' caption controls supported a role for wording in the
Fairlady Z example. The held-out experiment supplied evidence about a
dataset-wide pattern, while the car example showed how much a single result can
depend on what the captions say. [AI-aided notebook](phase-2/ai-aided/Phase2_SigLIP_Prism.ipynb)

### Where the two pairs agreed and differed

With separate code, both pairs found that retrieval forms by vision layer 9,
before the locale gap appears. Both found that ablating the final vision
feed-forward block erases the Fairlady Z gap, and that naming the car lets
English overtake Japanese. The AI-aided pair went broader, adding the text
encoder, dataset-wide geometry and attribution methods.

### Where AI helped and where we intervened

AI was most helpful for trying more analysis and visualization ideas and
turning the results into an interactive browser view. Some proposed methods
were hard to understand, and the number of plots made it harder to decide
what deserved follow-up. We chose the experiments to emphasize and refined the
AI-drafted slides. Browser testing surfaced a blank plot and layout problems
on smaller screens. We expected that blocking the most-attended patches would
hurt retrieval. The test showed a slight improvement in retrieval and made us
more cautious about using attention maps to judge which patches matter.

Comparing the pairs exposed one AI misinterpretation. The AI called the final
vision feed-forward block the model's "memory" for the Fairlady Z. The
human-only pair showed that about 4% of 350 images lose even more under the
same ablation, so we removed such labels from the written findings.
[Phase II interaction record](ai-interactions/phase-2-ai-aided.md)

### Lessons across both phases

In Phase I, we checked cultural groupings against their source and compared
GPU output with a CPU reference. In Phase II, we used held-out images,
ablations, and random controls to check the interpretations, and tested the
interactive views in a browser.

We came into the project knowing how quickly AI could produce analyses and
visualizations. We underestimated how much work it would take to guide AI on
choices that depended on our judgment. We had to decide which chart made a
comparison clearest, how much detail to show, and which findings to pursue.
In Phase II, asking for brevity still produced crowded outputs. We had to give
more specific feedback about what readers needed to see. We did not track effort
consistently enough to estimate the overall time saved after revision and
verification.

For future work, we would agree on the question and what evidence would answer
it before expanding the analysis, specify what readers should be able to see
in each chart, keep the data behind each figure, review the strongest claims
together, and test mechanisms the AI names against simple controls.
