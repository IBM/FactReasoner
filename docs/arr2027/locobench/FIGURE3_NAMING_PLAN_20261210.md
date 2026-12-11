# Figure 3 and model naming revision plan

Status: implemented and verified. See [FIGURE3_NAMING_AUDIT_20261210.md](FIGURE3_NAMING_AUDIT_20261210.md). The model key follows the user's two-column correction.

## Figure 3: grouped horizontal bars

- Replace the current points with grouped horizontal bars in the same three panels:
  all three versions ordered, unchanged pairs kept, and separation.
- Keep the two LCS rows, ten single-response model groups with three rating protocols
  each, and one clearly separated GPT-6 pairwise control. Keep the existing model order
  and saved values; do not select or reorder models by performance.
- Use light, muted fills for G-Eval, direct and truth-aware ratings. Give LCS and the
  pairwise control distinct light fills. Use dark gray or black 95% confidence-interval
  whiskers with visible end caps, drawn above the bars. A thin bar outline may help
  distinguish neighboring bars without competing with the whiskers.
- Bars start at zero on a common 0–100% scale. Preserve the reference line at 50% in
  the separation panel. Leave enough space within and between model groups for all
  three bars and their intervals to remain distinct at the final print size.
- Use the existing lower and upper question-cluster bootstrap endpoints, including
  asymmetric and collapsed intervals. Do not derive intervals from rounded numbers.
  Make zero-valued bars identifiable without inventing a positive bar length.
- Replace the marker legend with light color swatches. Update the caption to explain
  bars, 95% whiskers, tasks and the appendix model-name key. Preserve input and call-budget
  qualifications in the caption or its immediately referenced setup text.

## One naming convention

Use these short names throughout manuscript prose, captions, tables and plot labels:

| Short name | Full model name |
|---|---|
| GPT-6 | GPT-6-Sol |
| GPT-6 Luna | GPT-6 Luna |
| Haiku 5.5 | Claude Haiku 5.5 |
| gpt-oss | gpt-oss-120b |
| DeepSeek | DeepSeek-V4.1-Flash-1017 |
| GLM | GLM-5.3 |
| Nemotron | NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4 |
| Inkling | Inkling-2-Small |
| Muse | Muse-Spark-Open-816B-A42B-NVFP4 |
| Llama 3.3 | Llama-3.3-70B-Instruct |

Remove (on)/(off) from model names. Also move low/minimum effort out of name labels
so that a short name identifies the model consistently across the paper. Keep reasoning
and sampling choices explicit in the settings descriptions and tables. In particular,
the original sweep and fresh experiments use different settings for some models; removing
suffixes must not imply that those configurations are identical or pool their results.
Inkling and Muse's minimum requested effort must not be described as reasoning disabled.

Introduce a compact model key at the **beginning of the appendix**, before the technical
framework. Its only columns are **Short name** and **Full model name**; it contains no API identifiers.
Verify model identities against the saved configurations, including endpoint aliases. Replace
the existing model table from Appendix D with this key. Retain exact request/serving identifiers
in the reproducibility text, separate from the key. Keep a stable cross-reference from the
main setup and Figure 3.

GPT-6, GPT-6 Luna and GPT-6.1 are distinct models. Generation and committee models not in
the judge sweep retain their explicit names and roles; do not fold them into a judge alias.
Exact identifiers and verbatim prompts remain exact where they serve reproducibility.

## Implementation scope and consistency

1. Centralize short labels and full-name mappings for the presentation generators.
2. Change Figure 3's rendering in scripts/locobench_presentation.py.
3. Apply the same short labels to the four appendix plots and compact tables. Keep sample
   counts such as (N=...) in labels; those are denominators, not model-name suffixes.
4. Move the model key to the appendix opening and use consistent short names throughout
   all included sources, including current uses of Llama, Llama-3.3-70B, Haiku and full
   vendor/model names in explanatory prose. Retain full names where identifiers are being
   defined and use separate wording for configuration settings.
5. Update generated manuscript labels at their source so regeneration preserves the
   convention. Do not rewrite raw logs, internal configuration keys or historical records.
6. Correct stale cross-references found during this pass, including the extractor paragraph
   that still describes an additional graph-level Llama result as present in the reduced
   per-type table. Point to its archived result instead of adding an unintended comparison.

## Checks and deliverables

- Confirm Figure 3 retains exactly the same 33 conditions, values and interval endpoints:
  30 single-response conditions, two LCS extractors and one pairwise control.
- Render at the final manuscript size; inspect the light fills, dark whiskers, zero values,
  legend, group spacing and model names. Check that no whisker is hidden by a bar.
- Audit included prose, figures and tables for inconsistent aliases or settings embedded
  in short names. Verify the appendix key against the saved model identifiers.
- Regenerate the presentation, rebuild the PDF, and verify references and layout while
  keeping the main body within eight pages.
- Preserve the human-study placeholders and existing numerical results. No new model
  calls or human-study analysis are required.
- Deliver the revised Figure 3, paper PDF and a short audit of visual and naming checks.
