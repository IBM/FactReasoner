# Reference audit — 10 December 2026

Checked all **87 bibliography entries**, including the **60 distinct references cited across the main paper, attached appendix and separate supplement**. **No fabricated publication was found, and no publication identity remains unresolved.** The bibliography contains 86 distinct external works and one anonymous companion manuscript. All entries and citations were retained.

There are 55 cited entries in the main paper and attached appendix, and eight in the supplement; three occur in both. Verification covers every entry in `ref.bib`, including uncited entries. The standalone dataset survey is not included in either compiled document; its separate `survey.bib` is outside this audit.

## Verification method

- Compared 55 shared entries with the completed [LoCoBench audit](../locobench/REFERENCE_AUDIT_20261210.md) and reused its publication records. Authors and years match; remaining differences are title formatting, fuller venue names or omitted pages.
- Verified the remaining 31 external works using publication and dataset records, not nearest-title search matches alone. Sources include ACL Anthology and published PDFs, publisher-deposited Crossref records, AAAI, the official ICLR program, CEUR-WS, Touché, Zenodo, the authors’ Stanford book site and edition-specific library records.
- Checked the anonymous LoCoBench citation against the current local manuscript. It remains explicitly described as an anonymized submission, not an independently verified public publication.
- Followed both documents’ input trees and compared the source citation inventories with the compiled bibliography keys.

## Changes

- **Corrected `touche2026` to identify the CEUR extended version.** The original entry used the shorter overview title with the working-notes venue. The published CEUR PDF and proceedings index confirm the extended title, all 15 authors, volume 4283 and pages 6452–6477. Added these details, the publisher and a direct PDF link. The separate fallacy-dataset DOI was also verified and retained.
- Added **64 DOIs**, **21 source URLs**, **26 missing page ranges** and **three edition-specific ISBNs**. The existing ASAP DOI was retained.
- Removed the duplicate DOI text from ASAP’s `howpublished` field; its standard DOI field now provides the link.
- No cited work, citation command or supporting sentence required removal. No paper, appendix or supplement TeX source was edited.

## Checks that required care

- **Li et al. (2019):** Crossref reports pages 3922–3933, but both the current ACL record and the published PDF give **3924–3935**, as the bibliography already did. Rejected the stale metadata and retained the correct existing range.
- **Books:** the authors’ Stanford site establishes Koller and Friedman’s book identity, and a 2009 MIT Press edition record supports the cited year. A separate print catalogue record dated 2010 is not a reason to change it. Pearl’s 1988 Morgan Kaufmann book was checked against an edition record; a 1991 review by Henry Kyburg is a different work. The prior audit supplies edition-specific evidence for Bovens–Hartmann and Halliday–Hasan.
- **Author-name variants:** the published PDFs support the current names in QT30, GDTB, BECEL, the claim-decomposition paper and Nguyen–Litman, even where catalogue profiles omit middle names or use different spellings. Lightman et al.’s original arXiv record supports Yura Burda and Harri Edwards; ICLR profiles use Yuri Burda and Harrison Edwards. The ICLR 2024 program independently confirms the paper’s acceptance and links its OpenReview record.
- **Dataset provenance:** verified ASAP 2.0 (Zenodo 14781349), Webis-ArgQuality-20 (3780049) and Touché26-Fallacy-Detection (20671661). Webis’s cited paper supports the approximately 0.6 correlations among its quality dimensions. The Touché dataset record confirms the connection to Sahai et al. (2021) and the raw/enhanced text distinction used in the appendix.
- **Recent work:** Touché 2026 is supported by the published CEUR volume and dataset record. The 2025/2026 shared references, including LoReFact, retain the publication evidence from the preceding audit.
- **Access limits:** some publisher pages and OpenReview did not permit automated retrieval. Those entries were verified through other authoritative records; no inaccessible page was treated as proof that a reference was fabricated.

## Validation

- Rebuilt `main.pdf` and `supplement.pdf` with the repository’s build wrapper.
- All 60 distinct cited keys resolve. There are no undefined citations/references, duplicate labels, BibTeX warnings or overfull boxes.
- Page counts are unchanged from the PDFs present when this audit began: **57 pages** for the main paper with appendix and **20 pages** for the supplement. The older revision audit’s page count is not the current baseline.
- The first 10 main-paper pages and first 19 supplement pages, before the pages containing their bibliographies, have identical extracted text to the starting PDFs. Visually checked the complete rendered bibliographies, including the corrected Touché entry and the transition to the appendix.
- Of 441 pre-existing files recorded at the start, only the coherence bibliography and its two PDFs changed. All 59 coherence TeX files and all 231 LoCoBench files retain their original hashes. Figures, numerical results and pending human-study placeholders are unchanged.
- No experiments or human-study analysis were run. The existing experiment protection manifest was not modified.

[`reference_verification.json`](reference_verification.json) stores per-entry source records, metadata decisions, field changes, citation inventories and validation results. Raw retrievals and the pre-audit baseline are in `/private/tmp/coherence-reference-audit-20261210/`.

## Entry-by-entry source record

“Main + appendix” and “Supplement” describe the compiled citation sets. Uncited entries were checked as well.

| Key | Cited in | Disposition | Verified source |
|---|---|---|---|
| `alignscore` | Main + appendix | Retained | [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function](https://aclanthology.org/2023.acl-long.634/) |
| `amgoud2016` | Main + appendix; Supplement | Retained | [Evaluation of Arguments from Support Relations: Axioms and Semantics](https://www.ijcai.org/Proceedings/16/Papers/132.pdf) |
| `amgoud2018` | Supplement | Retained | [Weighted Bipolar Argumentation Graphs: Axioms and Semantics](https://doi.org/10.24963/ijcai.2018/720) |
| `anonlocobench` | Main + appendix | Retained local companion | [LoCoBench: Coherence Ladders for Evaluating the Logical Coherence of Long-Form Responses](../locobench/main.tex) |
| `baroni2019` | Main + appendix; Supplement | Retained | [From Fine-Grained Properties to Broad Principles for Gradual Argumentation: A Principled Spectrum](https://doi.org/10.1016/j.ijar.2018.11.019) |
| `barzilay` | Main + appendix | Retained | [Modeling Local Coherence: An Entity-Based Approach](https://doi.org/10.1162/coli.2008.34.1.1) |
| `becel` | Uncited | Retained | [BECEL: Benchmark for Consistency Evaluation of Language Models](https://aclanthology.org/2022.coling-1.324/) |
| `beliefbank` | Main + appendix | Retained | [BeliefBank: Adding Memory to a Pre-Trained Language Model for a Systematic Notion of Belief](https://aclanthology.org/2021.emnlp-main.697/) |
| `berant2011` | Uncited | Retained | [Global Learning of Typed Entailment Rules](https://aclanthology.org/P11-1062/) |
| `bovens2003` | Uncited | Retained | [Bayesian Epistemology](https://openlibrary.org/books/OL15554525M) |
| `cayrol2005` | Main + appendix; Supplement | Retained | [Graduality in Argumentation](https://doi.org/10.1613/jair.1411) |
| `chan2005` | Main + appendix | Retained | [On the Revision of Probabilistic Beliefs Using Uncertain Evidence](https://doi.org/10.1016/j.artint.2004.09.005) |
| `concord` | Main + appendix | Retained | [Enhancing Self-Consistency and Performance of Pre-Trained Language Models through Natural Language Inference](https://aclanthology.org/2022.emnlp-main.115/) |
| `contradoc` | Main + appendix | Retained | [ContraDoc: Understanding Self-Contradictions in Documents with Large Language Models](https://aclanthology.org/2024.naacl-long.362/) |
| `crossley2025asap` | Main + appendix | Retained | [A Large-Scale Corpus for Assessing Source-Based Writing Quality: ASAP 2.0](https://zenodo.org/records/14781349) |
| `crupi2007` | Main + appendix | Retained | [On Bayesian Measures of Evidential Support: Theoretical and Empirical Issues](https://doi.org/10.1086/520779) |
| `decode` | Uncited | Retained | [I like fish, especially dolphins: Addressing Contradictions in Dialogue Modeling](https://aclanthology.org/2021.acl-long.134/) |
| `discoscore` | Main + appendix | Retained | [DiscoScore: Evaluating Text Generation with BERT and Discourse Coherence](https://aclanthology.org/2023.eacl-main.278/) |
| `douven2007` | Uncited | Retained | [Measuring Coherence](https://doi.org/10.1007/s11229-006-9131-z) |
| `elazar2021` | Uncited | Retained | [Measuring and Improving Consistency in Pretrained Language Models](https://doi.org/10.1162/tacl_a_00410) |
| `entailmentbank` | Uncited | Retained | [Explaining Answers with Entailment Trees](https://aclanthology.org/2021.emnlp-main.585/) |
| `expertqa` | Main + appendix | Retained | [ExpertQA: Expert-Curated Questions and Attributed Answers](https://aclanthology.org/2024.naacl-long.167/) |
| `factcc` | Uncited | Retained | [Evaluating the Factual Consistency of Abstractive Text Summarization](https://aclanthology.org/2020.emnlp-main.750/) |
| `factreasoner` | Main + appendix | Retained | [FactReasoner: A Probabilistic Approach to Long-Form Factuality Assessment for Large Language Models](https://aclanthology.org/2025.findings-emnlp.785/) |
| `factscore` | Main + appendix | Retained | [FActScore: Fine-Grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://aclanthology.org/2023.emnlp-main.741/) |
| `fitelson1999` | Supplement | Retained | [The Plurality of Bayesian Measures of Confirmation and the Problem of Measure Sensitivity](https://doi.org/10.1086/392738) |
| `fitelson2003` | Main + appendix | Retained | [A Probabilistic Theory of Coherence](https://doi.org/10.1093/analys/63.3.194) |
| `gcdc` | Uncited | Retained | [Discourse Coherence in the Wild: A Dataset, Evaluation and Methods](https://aclanthology.org/W18-5023/) |
| `gdtb` | Main + appendix | Retained | [GDTB: Genre Diverse Data for English Shallow Discourse Parsing across Modalities, Text Types, and Domains](https://aclanthology.org/2024.emnlp-main.684/) |
| `geval` | Main + appendix | Retained | [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://aclanthology.org/2023.emnlp-main.153/) |
| `ghosh2016` | Main + appendix | Retained | [Coarse-grained Argumentation Features for Scoring Persuasive Essays](https://aclanthology.org/P16-2089/) |
| `gienapp2020` | Main + appendix | Retained | [Efficient Pairwise Annotation of Argument Quality](https://aclanthology.org/2020.acl-main.511/) |
| `good1950` | Main + appendix | Retained | [Probability and the Weighing of Evidence](https://openlibrary.org/books/OL6073652M) |
| `grant2006` | Main + appendix | Retained | [Measuring Inconsistency in Knowledgebases](https://doi.org/10.1007/s10844-006-2974-4) |
| `grosz1995` | Main + appendix | Retained | [Centering: A Framework for Modeling the Local Coherence of Discourse](https://aclanthology.org/J95-2003/) |
| `habernal2016` | Uncited | Retained | [Which argument is more convincing? Analyzing and predicting convincingness of Web arguments using bidirectional LSTM](https://aclanthology.org/P16-1150/) |
| `hallidayhasan1976` | Main + appendix | Retained | [Cohesion in English](https://openlibrary.org/books/OL4610807M) |
| `hobbs1979` | Uncited | Retained | [Coherence and Coreference](https://doi.org/10.1207/s15516709cog0301_4) |
| `hunter2010` | Uncited | Retained | [On the Measure of Conflicts: Shapley Inconsistency Values](https://doi.org/10.1016/j.artint.2010.06.001) |
| `hunter2013` | Supplement | Retained | [A Probabilistic Approach to Modelling Uncertain Logical Arguments](https://doi.org/10.1016/j.ijar.2012.08.003) |
| `kadavath` | Main + appendix | Retained | [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) |
| `kassner2023` | Uncited | Retained | [Language Models with Rationality](https://aclanthology.org/2023.emnlp-main.877/) |
| `koller2009probabilistic` | Main + appendix | Retained | [Probabilistic Graphical Models: Principles and Techniques](https://pgm.stanford.edu/) |
| `li` | Uncited | Retained | [Neural Net Models of Open-Domain Discourse Coherence](https://aclanthology.org/D17-1019/) |
| `li2019logic` | Uncited | Retained | [A Logic-Driven Framework for Consistency of Neural Models](https://aclanthology.org/D19-1405/) |
| `lightman2024` | Uncited | Retained | [Let's Verify Step by Step](https://iclr.cc/virtual/2024/poster/17549) |
| `lin2011` | Uncited | Retained | [Automatically Evaluating Text Coherence Using Discourse Relations](https://aclanthology.org/P11-1100/) |
| `liustrube` | Uncited | Retained | [Joint Modeling of Entities and Discourse Relations for Coherence Assessment](https://aclanthology.org/2025.emnlp-main.1113/) |
| `lorefact` | Main + appendix | Retained | [LoReFact: Bridging the Logic Gap in Fact-Checking](https://aclanthology.org/2026.findings-acl.346/) |
| `maccartney2009` | Main + appendix | Retained | [An Extended Model of Natural Logic](https://aclanthology.org/W09-3714/) |
| `maieutic` | Uncited | Retained | [Maieutic Prompting: Logically Consistent Reasoning with Recursive Explanations](https://aclanthology.org/2022.emnlp-main.82/) |
| `mann` | Main + appendix | Retained | [Rhetorical Structure Theory: Toward a Functional Theory of Text Organization](https://doi.org/10.1515/text.1.1988.8.3.243) |
| `milne1996` | Supplement | Retained | [log&#91;P(h/eb)/P(h/b)&#93; Is the One True Measure of Confirmation](https://doi.org/10.1086/289891) |
| `minicheck` | Main + appendix | Retained | [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents](https://aclanthology.org/2024.emnlp-main.499/) |
| `mln` | Main + appendix | Retained | [Markov Logic Networks](https://doi.org/10.1007/s10994-006-5833-1) |
| `mundler2024` | Main + appendix | Retained | [Self-contradictory Hallucinations of Large Language Models: Evaluation, Detection and Mitigation](https://openreview.net/forum?id=EmQSOi1X2f) |
| `nguyen2018` | Main + appendix | Retained | [Argument Mining for Improving the Automated Scoring of Persuasive Essays](https://ojs.aaai.org/index.php/AAAI/article/view/12046) |
| `olsson2002` | Main + appendix | Retained | [What Is the Problem of Coherence and Truth?](https://doi.org/10.2307/3655648) |
| `pdtb` | Main + appendix | Retained | [Penn Discourse Treebank Version 3.0](https://catalog.ldc.upenn.edu/LDC2019T05) |
| `pearl1988` | Main + appendix | Retained | [Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference](https://openlibrary.org/books/OL21685796M) |
| `persing2015` | Uncited | Retained | [Modeling Argument Strength in Student Essays](https://aclanthology.org/P15-1053/) |
| `psl` | Uncited | Retained | [Hinge-Loss Markov Random Fields and Probabilistic Soft Logic](https://www.jmlr.org/papers/v18/15-631.html) |
| `qt30` | Main + appendix | Retained | [QT30: A Corpus of Argument and Conflict in Broadcast Debate](https://aclanthology.org/2022.lrec-1.352/) |
| `receval` | Main + appendix | Retained | [ReCEval: Evaluating Reasoning Chains via Correctness and Informativeness](https://aclanthology.org/2023.emnlp-main.622/) |
| `ribeiro2019` | Uncited | Retained | [Are Red Roses Red? Evaluating Consistency of Question-Answering Models](https://aclanthology.org/P19-1621/) |
| `roscoe` | Main + appendix | Retained | [ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning](https://openreview.net/forum?id=xYlJRpzZtsY) |
| `safe` | Main + appendix | Retained | [Long-Form Factuality in Large Language Models](https://doi.org/10.52202/079017-2567) |
| `sahai2021` | Main + appendix | Retained | [Breaking Down the Invisible Wall of Informal Fallacies in Online Discussions](https://aclanthology.org/2021.acl-long.53/) |
| `selfcheckgpt` | Main + appendix | Retained | [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://aclanthology.org/2023.emnlp-main.557/) |
| `shogenji1999` | Main + appendix | Retained | [Is Coherence Truth Conducive?](https://doi.org/10.1093/analys/59.4.338) |
| `simbauq` | Main + appendix | Retained | [SIMBA UQ: Similarity-Based Aggregation for Uncertainty Quantification in Large Language Models](https://aclanthology.org/2025.findings-emnlp.859/) |
| `stab2017` | Main + appendix | Retained | [Parsing Argumentation Structures in Persuasive Essays](https://aclanthology.org/J17-3005/) |
| `summac` | Main + appendix | Retained | [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://doi.org/10.1162/tacl_a_00453) |
| `summeval` | Main + appendix | Retained | [SummEval: Re-evaluating Summarization Evaluation](https://doi.org/10.1162/tacl_a_00373) |
| `thagard1989` | Main + appendix | Retained | [Explanatory Coherence](https://doi.org/10.1017/s0140525x00057046) |
| `thagard1998` | Uncited | Retained | [Coherence as Constraint Satisfaction](https://doi.org/10.1207/s15516709cog2201_1) |
| `thimm2012` | Supplement | Retained | [A Probabilistic Semantics for Abstract Argumentation](https://doi.org/10.3233/978-1-61499-098-7-750) |
| `thimm2013` | Main + appendix | Retained | [Inconsistency Measures for Probabilistic Logics](https://doi.org/10.1016/j.artint.2013.02.001) |
| `touche2026` | Main + appendix | Corrected extended-version metadata | [Overview of Touché 2026: Argumentation Systems --- Extended Version](https://ceur-ws.org/Vol-4283/paper492.pdf) |
| `veriscore` | Main + appendix | Retained | [VeriScore: Evaluating the Factuality of Verifiable Claims in Long-Form Text Generation](https://aclanthology.org/2024.findings-emnlp.552/) |
| `wachsmuth2016` | Main + appendix | Retained | [Using Argument Mining to Assess the Argumentation Quality of Essays](https://aclanthology.org/C16-1158/) |
| `wachsmuth2017` | Uncited | Retained | [Computational Argumentation Quality Assessment in Natural Language](https://aclanthology.org/E17-1017/) |
| `wanner2024` | Uncited | Retained | [A Closer Look at Claim Decomposition](https://aclanthology.org/2024.starsem-1.13/) |
| `welleck2019` | Uncited | Retained | [Dialogue Natural Language Inference](https://aclanthology.org/P19-1363/) |
| `wmb` | Main + appendix | Retained | [Bounding the Partition Function using Hölder's Inequality](https://www.ics.uci.edu/~ihler/papers/icml11.pdf) |
| `xiong` | Main + appendix | Retained | [Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs](https://openreview.net/forum?id=gjeQKFxFpZ) |
| `zheng2023judge` | Uncited | Retained | [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://doi.org/10.52202/075280-2020) |

Verified: `2026-12-10T14:15:55.653023+00:00`.
