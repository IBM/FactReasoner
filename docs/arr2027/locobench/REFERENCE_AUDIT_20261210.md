# Reference audit — 10 December 2026

Checked all **81 original bibliography entries**, including the **29 cited entries** in the main paper and attached appendix. **No fabricated publication was found, and no publication identity remains unresolved.** There are 79 distinct external works, one anonymous companion manuscript and one duplicated external entry.

The external works were checked against publication records, rather than accepted from title-search matches alone. The anonymous companion was verified against the local manuscript; it remains explicitly described as an anonymized submission, not a separately verified public publication.

## Changes

- Removed the unused `factverify` entry because it exactly duplicated `fleek`. FLEEK itself is a verified EMNLP 2023 paper. Neither key was cited in the compiled paper.
- Retained all 29 cited entries. No citation or supporting sentence needed removal from the main paper or appendix.
- Added 63 verified DOIs and 16 source URLs to the 79 retained external entries, plus three ISBNs identifying the cited print editions.
- Filled in 14 missing page ranges from publication records. Promoted two URLs from note fields to standard URL/DOI fields to avoid duplicate display.
- Preserved titles, author identities, publication years and venues. The main and appendix TeX sources, figures, results and pending human-study sections are unchanged.

## Checks that required care

- **Books and editions:** Bovens and Hartmann's cited 2003 print edition and Krippendorff's 2018 fourth-edition release are supported by edition-specific catalogue records. Later digital-publication dates do not make these citations fictitious. Halliday and Hasan's 1976 Longman edition was checked separately from its 2014 reissue.
- **Author variants:** ACL metadata and PDFs use different variants for some names in FLEEK, FactReasoner, ConCoRD, ROSCOE and SIMBA UQ. The existing author names were checked against the paper or arXiv record and retained. In particular, FLEEK's PDF spells the name Anton Belyi, although the Anthology metadata uses Anton Belyy.
- **Recent papers:** the ACL Anthology confirms the 2025 and 2026 records, including LoReFact. Its published appendix explicitly uses function-style prompts and Python return values, supporting the citation in the reproduction appendix.
- **False search matches:** rejected same-title book reviews, later reprints, different PDTB releases and unrelated nearest-title results. ICLR papers were checked against accepted-paper records; the partition-function paper was checked against ICML 2011 and its author-hosted PDF.
- **Identifiers:** checked the existing arXiv and Anthology identifiers against the corresponding records. Added identifiers refer to the cited works, not search-result candidates.

## Validation

- All 29 citation keys resolve; the bibliography has 80 unique keys after deduplication.
- BibTeX and LaTeX complete without warnings about missing citations/references, duplicate labels, oversized floats or overfull boxes.
- The PDF remains 46 pages; the complete main conclusion ends on page 7.
- All 313 protected benchmark/study/companion input hashes match. Every main/appendix TeX source, figure and numerical result is unchanged.
- No experiments or human-study analysis were run.

`reference_verification.json` stores the per-entry records and sources. Raw retrievals and the pre-audit baseline are in `/private/tmp/locobench-reference-audit-20261210/`.

## Entry-by-entry source record

“Cited” includes the main paper and attached appendix. A linked record establishes the publication identity; edition and author-variant decisions are explained above.

| Key | Cited | Disposition | Verified source |
|---|---|---|---|
| `altannotator` | No | Retained | [The Alternative Annotator Test for LLM-as-a-Judge: How to Statistically Justify Replacing Human Annotators with LLMs](https://aclanthology.org/2025.acl-long.782/) |
| `amgoud2016` | No | Retained | [Evaluation of Arguments from Support Relations: Axioms and Semantics](https://www.ijcai.org/Proceedings/16/Papers/132.pdf) |
| `amgoud2018` | No | Retained | [Weighted Bipolar Argumentation Graphs: Axioms and Semantics](https://doi.org/10.24963/ijcai.2018/720) |
| `anoncoherence` | Yes | Retained local companion | [Beyond Individual Claims: Probabilistic Logical Coherence for Long-Form LLM Evaluation](../coherence/main.tex) |
| `baroni2019` | No | Retained | [From Fine-Grained Properties to Broad Principles for Gradual Argumentation: A Principled Spectrum](https://doi.org/10.1016/j.ijar.2018.11.019) |
| `barzilay` | Yes | Retained | [Modeling Local Coherence: An Entity-Based Approach](https://doi.org/10.1162/coli.2008.34.1.1) |
| `beliefbank` | No | Retained | [BeliefBank: Adding Memory to a Pre-Trained Language Model for a Systematic Notion of Belief](https://aclanthology.org/2021.emnlp-main.697/) |
| `bovens2003` | No | Retained | [Bayesian Epistemology](https://openlibrary.org/books/OL15554525M) |
| `bradleyterry` | Yes | Retained | [Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons](https://doi.org/10.1093/biomet/39.3-4.324) |
| `cayrol2005` | No | Retained | [Graduality in Argumentation](https://doi.org/10.1613/jair.1411) |
| `concord` | No | Retained | [Enhancing Self-Consistency and Performance of Pre-Trained Language Models through Natural Language Inference](https://aclanthology.org/2022.emnlp-main.115/) |
| `crupi2007` | No | Retained | [On Bayesian Measures of Evidential Support: Theoretical and Empirical Issues](https://doi.org/10.1086/520779) |
| `discoscore` | No | Retained | [DiscoScore: Evaluating Text Generation with BERT and Discourse Coherence](https://aclanthology.org/2023.eacl-main.278/) |
| `douven2007` | No | Retained | [Measuring Coherence](https://doi.org/10.1007/s11229-006-9131-z) |
| `elazar2021` | No | Retained | [Measuring and Improving Consistency in Pretrained Language Models](https://doi.org/10.1162/tacl_a_00410) |
| `entailmentbank` | No | Retained | [Explaining Answers with Entailment Trees](https://aclanthology.org/2021.emnlp-main.585/) |
| `factreasoner` | Yes | Retained | [FactReasoner: A Probabilistic Approach to Long-Form Factuality Assessment for Large Language Models](https://aclanthology.org/2025.findings-emnlp.785/) |
| `factscore` | Yes | Retained | [FActScore: Fine-Grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://aclanthology.org/2023.emnlp-main.741/) |
| `factverify` | No | Removed duplicate of `fleek` | [FLEEK: Factual Error Detection and Correction with Evidence Retrieved from External Knowledge](https://aclanthology.org/2023.emnlp-demo.10/) |
| `fitelson1999` | No | Retained | [The Plurality of Bayesian Measures of Confirmation and the Problem of Measure Sensitivity](https://doi.org/10.1086/392738) |
| `fitelson2003` | No | Retained | [A Probabilistic Theory of Coherence](https://doi.org/10.1093/analys/63.3.194) |
| `fleek` | No | Retained | [FLEEK: Factual Error Detection and Correction with Evidence Retrieved from External Knowledge](https://aclanthology.org/2023.emnlp-demo.10/) |
| `geval` | Yes | Retained | [G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://aclanthology.org/2023.emnlp-main.153/) |
| `good1950` | No | Retained | [Probability and the Weighing of Evidence](https://openlibrary.org/books/OL6073652M) |
| `hunter2013` | No | Retained | [A Probabilistic Approach to Modelling Uncertain Logical Arguments](https://doi.org/10.1016/j.ijar.2012.08.003) |
| `kadavath` | No | Retained | [Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) |
| `krippendorff` | Yes | Retained | [Content Analysis: An Introduction to Its Methodology](https://openlibrary.org/books/OL27362796M) |
| `li` | No | Retained | [Neural Net Models of Open-Domain Discourse Coherence](https://aclanthology.org/D17-1019/) |
| `liustrube` | No | Retained | [Joint Modeling of Entities and Discourse Relations for Coherence Assessment](https://aclanthology.org/2025.emnlp-main.1113/) |
| `lorefact` | Yes | Retained | [LoReFact: Bridging the Logic Gap in Fact-Checking](https://aclanthology.org/2026.findings-acl.346/) |
| `maccartney2009` | No | Retained | [An Extended Model of Natural Logic](https://aclanthology.org/W09-3714/) |
| `maieutic` | No | Retained | [Maieutic Prompting: Logically Consistent Reasoning with Recursive Explanations](https://aclanthology.org/2022.emnlp-main.82/) |
| `mann` | Yes | Retained | [Rhetorical Structure Theory: Toward a Functional Theory of Text Organization](https://doi.org/10.1515/text.1.1988.8.3.243) |
| `milne1996` | No | Retained | [log[P(h/eb)/P(h/b)] Is the One True Measure of Confirmation](https://doi.org/10.1086/289891) |
| `mln` | No | Retained | [Markov Logic Networks](https://doi.org/10.1007/s10994-006-5833-1) |
| `mundler2024` | Yes | Retained | [Self-contradictory Hallucinations of Large Language Models: Evaluation, Detection and Mitigation](https://openreview.net/forum?id=EmQSOi1X2f) |
| `olsson2002` | Yes | Retained | [What Is the Problem of Coherence and Truth?](https://doi.org/10.2307/3655648) |
| `pdtb` | Yes | Retained | [Penn Discourse Treebank Version 3.0](https://catalog.ldc.upenn.edu/LDC2019T05) |
| `psl` | No | Retained | [Hinge-Loss Markov Random Fields and Probabilistic Soft Logic](https://www.jmlr.org/papers/v18/15-631.html) |
| `receval` | No | Retained | [ReCEval: Evaluating Reasoning Chains via Correctness and Informativeness](https://aclanthology.org/2023.emnlp-main.622/) |
| `roscoe` | No | Retained | [ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning](https://openreview.net/forum?id=xYlJRpzZtsY) |
| `safe` | Yes | Retained | [Long-Form Factuality in Large Language Models](https://doi.org/10.52202/079017-2567) |
| `selfcheckgpt` | Yes | Retained | [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://aclanthology.org/2023.emnlp-main.557/) |
| `shogenji1999` | Yes | Retained | [Is Coherence Truth Conducive?](https://doi.org/10.1093/analys/59.4.338) |
| `simbauq` | No | Retained | [SIMBA UQ: Similarity-Based Aggregation for Uncertainty Quantification in Large Language Models](https://aclanthology.org/2025.findings-emnlp.859/) |
| `stab2017` | No | Retained | [Parsing Argumentation Structures in Persuasive Essays](https://aclanthology.org/J17-3005/) |
| `steenmarkert` | No | Retained | [How to Find Strong Summary Coherence Measures? A Toolbox and a Comparative Study for Summary Coherence Measure Evaluation](https://aclanthology.org/2022.coling-1.527/) |
| `summac` | Yes | Retained | [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://doi.org/10.1162/tacl_a_00453) |
| `summeval` | Yes | Retained | [SummEval: Re-evaluating Summarization Evaluation](https://doi.org/10.1162/tacl_a_00373) |
| `thagard1989` | Yes | Retained | [Explanatory Coherence](https://doi.org/10.1017/s0140525x00057046) |
| `thagard1998` | No | Retained | [Coherence as Constraint Satisfaction](https://doi.org/10.1207/s15516709cog2201_1) |
| `thimm2012` | No | Retained | [A Probabilistic Semantics for Abstract Argumentation](https://doi.org/10.3233/978-1-61499-098-7-750) |
| `veriscore` | Yes | Retained | [VeriScore: Evaluating the Factuality of Verifiable Claims in Long-Form Text Generation](https://aclanthology.org/2024.findings-emnlp.552/) |
| `wachsmuth2017` | No | Retained | [Computational Argumentation Quality Assessment in Natural Language](https://aclanthology.org/E17-1017/) |
| `wmb` | No | Retained | [Bounding the Partition Function using Hölder's Inequality](https://www.ics.uci.edu/~ihler/papers/icml11.pdf) |
| `xiong` | No | Retained | [Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs](https://openreview.net/forum?id=gjeQKFxFpZ) |
| `zheng2023judge` | Yes | Retained | [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://doi.org/10.52202/075280-2020) |
| `gcdc` | Yes | Retained | [Discourse Coherence in the Wild: A Dataset, Evaluation and Methods](https://aclanthology.org/W18-5023/) |
| `contrastsets` | No | Retained | [Evaluating Models' Local Decision Boundaries via Contrast Sets](https://aclanthology.org/2020.findings-emnlp.117/) |
| `kaushik2020` | No | Retained | [Learning the Difference that Makes a Difference with Counterfactually-Augmented Data](https://openreview.net/forum?id=Sklgs0NFvr) |
| `checklist` | No | Retained | [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/) |
| `gururangan2018` | No | Retained | [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017/) |
| `gilardi2023` | No | Retained | [ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks](https://doi.org/10.1073/pnas.2305016120) |
| `chiang2023` | No | Retained | [Can Large Language Models Be an Alternative to Human Evaluations?](https://aclanthology.org/2023.acl-long.870/) |
| `frank` | Yes | Retained | [Understanding Factuality in Abstractive Summarization with FRANK: A Benchmark for Factuality Metrics](https://aclanthology.org/2021.naacl-main.383/) |
| `datasheets` | Yes | Retained | [Datasheets for Datasets](https://doi.org/10.1145/3458723) |
| `hobbs1979` | Yes | Retained | [Coherence and Coreference](https://doi.org/10.1207/s15516709cog0301_4) |
| `grosz1995` | Yes | Retained | [Centering: A Framework for Modeling the Local Coherence of Discourse](https://aclanthology.org/J95-2003/) |
| `hallidayhasan1976` | Yes | Retained | [Cohesion in English](https://openlibrary.org/books/OL4610807M) |
| `fbi` | No | Retained | [Finding Blind Spots in Evaluator LLMs with Interpretable Checklists](https://aclanthology.org/2024.emnlp-main.911/) |
| `sai2021` | No | Retained | [Perturbation CheckLists for Evaluating NLG Evaluation Metrics](https://aclanthology.org/2021.emnlp-main.575/) |
| `contradoc` | Yes | Retained | [ContraDoc: Understanding Self-Contradictions in Documents with Large Language Models](https://aclanthology.org/2024.naacl-long.362/) |
| `cohesentia` | Yes | Retained | [CoheSentia: A Novel Benchmark of Incremental versus Holistic Assessment of Coherence in Generated Texts](https://aclanthology.org/2023.emnlp-main.324/) |
| `snac` | No | Retained | [SNaC: Coherence Error Detection for Narrative Summarization](https://aclanthology.org/2022.emnlp-main.29/) |
| `laban2021` | Yes | Retained | [Can Transformer Models Measure Coherence In Text: Re-Thinking the Shuffle Test](https://aclanthology.org/2021.acl-short.134/) |
| `reveal` | No | Retained | [A Chain-of-Thought Is as Strong as Its Weakest Link: A Benchmark for Verifiers of Reasoning Chains](https://aclanthology.org/2024.acl-long.254/) |
| `jin2022` | No | Retained | [Logical Fallacy Detection](https://aclanthology.org/2022.findings-emnlp.532/) |
| `folio` | No | Retained | [FOLIO: Natural Language Reasoning with First-Order Logic](https://aclanthology.org/2024.emnlp-main.1229/) |
| `proofwriter` | No | Retained | [ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language](https://aclanthology.org/2021.findings-acl.317/) |
| `ruletaker` | No | Retained | [Transformers as Soft Reasoners over Language](https://doi.org/10.24963/ijcai.2020/537) |
| `logicnli` | No | Retained | [Diagnosing the First-Order Logical Reasoning Ability Through LogicNLI](https://aclanthology.org/2021.emnlp-main.303/) |

Verified: `2026-12-10T14:05:34.186582+00:00`.
