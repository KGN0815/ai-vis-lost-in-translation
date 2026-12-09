# Phase II AI Interaction Record

**Project** - Lost in Translation  
**Course** - AI and Visualization (364.037 UE), JKU Linz  
**AI-aided pair** - Jakob Schwarzmaier (K12325928) and William Johann Strouhal (K12240477)  
**Model and data** - `google/siglip2-base-patch16-256` on XM3600 (3,600 images, 36 locales, 261,375 captions)  
**AI tools** - Codex coding assistant; models GPT Sol 6.2 and Gemini Neon

## Key prompts and decisions

We built on the Phase I results and gave them to the AI as context, together with all Phase II requirements.

1. **Check the Phase II requirements and reproduce the Phase I baseline.** We carried forward the matching-locale result and the Fairlady Z comparison.
2. **Test what drives the matching-locale score gap.** We analyzed the entire dataset. We kept the language-offset experiment because it tests the offset removal on separate, held-out images.
3. **Compare layers and explanation methods.** We inspected 12 text layers, 12 vision layers and 12 attention-pooling heads. We compared Latent Integrated Gradients, Chefer-MAP, Pixel Integrated Gradients and Grid LIME.
4. **Test which components contribute to the gap.** The AI produced many promising results. We decided to focus on the vision and text layers and on the language offsets.
5. **Simplify the explorer and prepare the talk.** We asked Codex for a research-note layout using the existing results. Codex drafted the slides, which we then refined ourselves.

## What failed or changed

- **Too much information:** The AI produced more results than we could investigate. We had to decide what to focus on and pursue further.
- **Image patches:** Patches are small parts of a photo. We expected the patches the model attended to most to help it find the right photo. When we blocked those patches, it found the right photo slightly more often.
- **Overconfident interpretations:** The AI labelled single blocks as mechanisms, for example the final vision feed-forward block as the model's "memory" for the Fairlady Z. Its own ranking showed that three early vision attention blocks reduced the car gap as much or more. The human-only pair's comparison with 350 images showed the car photo was an extreme case, not a special one. We removed such labels and toned down words like "proving" in the findings and notebook text.
- **Browser testing:** When we opened the interactive page, one plot was blank and parts of the layout did not fit on smaller screens.
- **Verbose AI:** Even when we asked for brevity, most results were crowded with text. The AI adapted only after several prompts.
- **Too complex approaches:** Some suggested methods were hard for us to understand, and we needed extra time to follow several concepts and approaches.

## Checks and practices we kept

- We kept all plots with interesting results but focused on specific findings.
- We kept held-out images, ablations and random controls to test interpretations.
- We checked the formatting and interactive results at every slider setting and kept the HTML format.
- We saved the data behind each figure so layout edits needed no reruns.
- We checked AI-named mechanisms against simpler controls, including the human-only pair's results.
