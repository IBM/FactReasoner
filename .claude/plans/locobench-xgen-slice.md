# LoCoBench cross-generator slice (plan, 2026-12-06)

Goal: answer the reviewer question "are the results specific to Claude Opus 5?" with a small
slice written by other vendors' generators, built and evaluated exactly like the 240-family
release. The 240 Opus 5 families stay the main release and the main results.

## What we know (aborted 3-generator run, `data/locobench-slot3-test.aborted-3gen/`)

| generator | attempts | admitted | failures |
|---|---|---|---|
| Claude Opus 5 | 5 | 5 | none |
| GPT-6.1 Sol | 12 (6 families) | 0 | V3 fluency/organization below 4 by 2-3 of 3 auditors (8), leakage (2), claim stated twice in a filler (2) |
| Gemini 3.1 Pro | 7 (4 families) | 1 | template under 420 words (2), S4 output format (2), V3 fluency (2) |

The GPT rejections are genuine: all three auditors, its own vendor's GPT-5.6 included, scored
fluency 3, and the prose is stilted ("which resulted in the luminescence analysis yielding ...").
The fix is generation-side, not a looser gate.

Gateway models (2026-12-06) not used anywhere in the project: `gcp/gemini-4-carbon`,
`gcp/gemini-4-neon`, `azure/gpt-6-astra`.

## Design decisions (recommended; need the user's confirmation)

1. **Generators: two non-Claude vendors, 48 families each** (12 per primary type + CONTROL,
   the 36 topics, new questions deduplicated against the release). Two vendors answer "is it
   Claude?" better than one larger slice. Each slice has about 108 increase pairs, giving
   cluster-bootstrap CIs of about ±9 pp per slice and ±6 pp pooled. That is enough to replicate the large
   effects (judges missing about half, the shortcut composite, the pairwise judges' lead), not small
   differences.
   - Gemini: the strongest Gemini 4 model (`gemini-4-carbon` or `-neon`, picked by the probe).
   - OpenAI: `gpt-6-astra` if the probe shows a frontier model; otherwise `gpt-6-sol`. GPT-6 Sol is
     also the reference miner and judge anchor, so its slice carries a self-evaluation confound,
     which we would report.
2. **Committee unchanged:** GPT-6.1 Sol, Gemini 3.1 Pro, Claude Opus 5.5. None of them is a
   generator, and each generator shares a vendor with exactly one member, the same as for Opus 5.
   Only the generator changes.
3. **Gates and thresholds frozen** (V3 floor 4, S4 word range, SV5 majority, all checks).
4. **Prompt-adaptation policy.** The shared prompts stay byte-identical. Each generator may get
   a short appended *style addendum* (S4 and, if needed, S3/SF) plus parser tolerance fixes in
   code. Addenda are developed on dev-only questions (never a test question), frozen before the
   slice runs, and printed verbatim in the appendix. At most 3 adaptation rounds. If a generator's
   first-attempt admission is still below 50% after round 3, it is dropped, and that is reported
   as a finding (the gates are generator-dependent).
5. **Not in the human study.** The key hash stays frozen; a slice add-on would be a later deviation.

## Phases

**P0. Probe (free or a few cents).** Identify the tier of gemini-4-carbon/neon and gpt-6-astra with one
short call each. Check reasoning defaults and output length limits. Confirm the decisions above with the user.

**P1. Baseline pilot (paid; approval).** Run 8 dev-only families per generator with unchanged
prompts. Record per-gate pass rates against Opus 5 on the pilot (`--report`).

**P2. Adapt (paid; up to 3 rounds of 8 families per generator).** Write the addenda against the failing
gates: GPT needs fluency, claims stated once, no leakage; Gemini needs length and output format. Freeze on
reaching at least 60% first-attempt admission with no gate more than 20 pp below Opus 5's.
Commit the prompts and config: `configs/locobench_slot3_xgen.json`, with `generators` carrying
per-generator addenda, `split: "xgen"`, `seed` ≠ 0 and `LOCOBENCH_NO_CACHE=1`.

**P3. Pre-register the analysis** (`docs/arr2027/locobench/xgen_prereg.md`, committed before P4):
- R1: system ranking preserved. Kendall tau between each slice and the release on rise and kept rates over
  the Figure 4 systems.
- R2: single-response judges rise on far fewer increases than pairwise judges in every slice.
- R3: the shortcut composite's rise rate per slice, with the hard subset recomputed by the same rule.
- R4: LCS rise and kept rates within the release's CI.
- Descriptives: admission per gate, length, marker phrases (incl. "cannot be squared"), novel
  content words, meta-talk, stipulated share, duplicate questions.

**P4. Generate (paid; approval).** `python -m fact_reasoner.locobench.cli_slot3` with the xgen
config, giving `data/locobench-slot3-xgen/`, with one sub-split per generator or a `generator` field
per family. Expect about 3 h at 12 workers.

**P5. Post-process with the release's pipeline.** Parameterize the hardcoded
`data/locobench-slot3-test` / `results/arr2027_slot3_test` paths (`--data`, `--out`) in
`locobench_alt_relabel.py`, `locobench_repair.py`, `locobench_reference.py`,
`run_judge_sweep.py` (new split), `locobench_paper_stats.py` and `locobench_order_audit.py`.
Run the alt relabel and repair with response-only votes and the same hand-decision rule, logged in
`label_repairs*.json`.

**P6. Evaluate.** Run the same baselines, composites, NLI, miner arms (graph GPT-6, graph and pair
gpt-oss, pair llama), the GPT-6 judges with 5 runs, the open-weight sweep (free, 3 runs), and the tier-1
frontier judges (one run, default reasoning). Results go to `results/arr2027_slot3_xgen/`.

**P7. Paper.** Add a new subsection in Sec. 6 ("Other generators") with one compact figure or table of the release
next to each slice for the Figure 4 panels. The full tables and the addenda go in the appendix, plus one
abstract sentence. Rewrite the "One generator" Limitations item. Macros come from scripts (`\xg...`), and call
counts are reported but never cost. The coherence paper is unchanged unless the user decides otherwise.

## Rough budget (gateway; release: about $430 for 240 families)

About $1.8 per family for Opus. Assume about 2× that for more rejections: about $170 per 48-family slice,
plus about $100–150 for P1–P2, about $30 for repair votes and about $50–100 for the GPT-6 arms and judges
on both slices. Total about $500–650 for two generators. These are estimates, to be checked against P1 spend.

## Alternative (user, 2026-12-06): full 240-family Gemini 4 slice, same committee

Prices from the gateway's `/model/info` (USD per 1M input/output tokens): Opus 5 3.80/19,
gemini-4-carbon 2/10, gemini-4-neon 3/15, committee GPT-6.1 Sol 2/10, Gemini 3.1 Pro 2/12,
Opus 5.5 3.04/15.2. Release run: $430 for 240 families (main $384 + retries/fills), 11,610 calls,
88% committee (SV5 5,355, V3 2,875, SV1 1,134, V4 861) and 12% generator (1,385). No per-call token
logs, so the split assumes the generator is about 40% of spend, i.e. about $170 generator + $260 committee.
Generation estimate (carbon / neon): low $350 / $390, base $460 / $530, high $720 / $890. The
high case means 2.5× reasoning tokens and about 1.5 extra rejected attempts per family; a
template-stage rejection costs about 1/3 of a full family. Add about $60–120 for the adaptation pilot,
about $20–40 for repair votes and about $100 (uncertain) for the GPT-6 miner and judge arms. The open-weight
sweep is free.
