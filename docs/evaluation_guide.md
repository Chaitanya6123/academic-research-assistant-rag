# Days 9, 10, and 12: Evidence Checking and Answer Evaluation

## Evidence threshold

`python -m scripts.calibrate_evidence_threshold` compares each reference answer with its own evidence quotes (40 matching pairs) and with quotes from other papers (1,440 unrelated pairs).

| Threshold | Matching accepted | Unrelated accepted |
|---|---|---|
| 0.10 | 97.5% | 2.8% |
| 0.15 | 95.0% | 0.8% |
| 0.20 | 92.5% | 0.1% |
| **0.25** | **90.0%** | **0.0%** |
| 0.30 | 87.5% | 0.0% |
| 0.35 | 82.5% | 0.0% |
| 0.40 | 72.5% | 0.0% |

This is an easy proxy test on short quotes. It does not show that the checker catches wrong details from the correct paper. Report it with that caveat.

## Experiment procedure

1. Add the 10 papers to `../data/papers` and set the API key.
2. Check that page numbers and quotes in the dataset match your PDF versions.
3. Trial: `python -m scripts.run_answer_evaluation --limit 3`
4. Full run: `python -m scripts.run_answer_evaluation`
5. Score `manual_correctness` and `manual_citation_support` in `results.csv`.
6. Summarize: `python -m scripts.run_answer_evaluation --score-manual PATH/results.csv`

Keep the model, chunking, and `top_k` fixed when comparing methods. Do not report `--offline` runs.

## Manual scoring rubric

| Score | Correctness | Citation support |
|---|---|---|
| 1 | Matches the reference answer | Cited pages support every claim |
| 0.5 | Partly correct or incomplete | Some claims are supported |
| 0 | Wrong, or abstains although the answer exists | Missing, invented, or unsupportive |

Open the cited page when scoring support. If possible, have both partners score a sample and discuss differences.

## Automatic metrics

| Metric | Meaning |
|---|---|
| `answer_f1` | Word overlap with the reference answer |
| `cited_gold_source` / `cited_gold_page` | Verified citation of the expected paper / page |
| `citation_validity` | Share of citations pointing to retrieved pages |
| `citation_coverage` | Share of sentences with a citation |
| `supported_sentence_rate` | Share of sentences passing the evidence check |
| `abstention_rate` | Share of full refusals |

`answer_f1` penalizes valid paraphrases and longer answers. Use manual scores for conclusions. Retrieval Recall@5 and MRR are separate tasks.

## Results (fill in after the full run)

| Measure | Keyword | Semantic | Hybrid |
|---|---|---|---|
| Manual correctness | pending | pending | pending |
| Manual citation support | pending | pending | pending |
| answer_f1 | pending | pending | pending |
| cited_gold_page | pending | pending | pending |
| citation_validity | pending | pending | pending |
| supported_sentence_rate | pending | pending | pending |
| abstention_rate | pending | pending | pending |

Interpretation: pending.
