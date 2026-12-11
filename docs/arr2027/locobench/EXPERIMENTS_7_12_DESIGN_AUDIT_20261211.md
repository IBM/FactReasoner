# E7–E12 design audit — 11 December 2026

The new package is specified in the [protocol](EXPERIMENTS_7_12_PROTOCOL_20261211.md)
and [analysis specification](EXPERIMENTS_7_12_ANALYSIS_SPEC_20261211.md). Selection,
prospective plan slots, permutations, model settings, proposed rating templates,
request budgets and source hashes are saved. **No experiment was launched and no
new result was inserted into either paper.** The human study remains pending.

## Design decisions

- Core: E10a saved-output analysis, E8 claim-order permutations, E10b independent
  repeats, and E7 complete semantic pairs admitted after a pilot gate.
- Extension: E9 new questions with two independent writers, E11 automatic/oracle
  localization and validated near/far pairs, and E12 two fixed rating alternatives.
- The existing-data panels contain 60 distinct questions in total. A small overlap
  with earlier panels is declared; these are released-data diagnostics. E9 alone
  proposes new questions/templates, with 24 test and six development plan slots.
- LCS is primary. GPT-6, gpt-oss and Muse retain their E6 settings. Ratings use
  five integer 0–100 calls. Signed sums remain secondary and require no extra calls.
- E8 has a fresh canonical baseline; E12 has a fresh contemporaneous graph and
  baseline-rating anchor. Only the declared E8/E10b canonical requests are shared.
- Primary statistics, missingness rules, feasibility gates, pointwise intervals
  and formal comparison families are explicit. E8 uses three-view label
  permutations for its formal test; it does not sign-flip a two-versus-one mean.
  Small diagnostic panels cannot establish equivalence from a null result.
- The rating templates preserve E6's single-bracket integer format. Generation
  and validation prompts and the eventual rendered inputs must still be frozen
  during implementation before test collection, as specified in the protocol.

Nominal test evaluation is 43,680 requests for the core or 62,400 for the full
package. Development and construction are additional. E6-based projections give
about 161 million evaluation tokens and $209 in accounted GPT-6 gateway usage;
CB/RITS prices are unknown, and construction/development are excluded from that
estimate. Technical ceilings and bounded retries are recorded in the design.

## Checks completed

The offline builder ran twice and reproduced byte-identical design/selection
JSONs. Checks verified population sizes, response unions, development separation,
type/domain balance, generator/placement balance, 120 permutation bijections,
all request totals, local document links, prompt placeholders, and specification
and source hashes. This checks the design; it does not claim that an experiment
runner or selector has been implemented or tested.

Preservation checks matched 4,975 protected scientific files, all 5,965 X1 input
hashes, the completed package's raw calls and analysis, 22 manuscript assets and
the paper PDF. Six operating-system metadata files were excluded from scientific
hash checking. The new experiment output directories do not exist.

The machine-readable record is
[`experiments_7_12_design_verification.json`](experiments_7_12_design_verification.json).
The previous protocols and reported results remain unchanged. Implementation
acceptance checks, including scorer invariance after ID remapping, remain listed
in the analysis specification for the later execution task.
