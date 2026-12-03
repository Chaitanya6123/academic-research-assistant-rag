# Evaluation Guide

## 1. Evidence Threshold Calibration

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

The selected default evidence threshold is 0.25.

This is an easy proxy test using short quotes. It does not show that the checker catches incorrect details from the correct paper. Interpret the results with that limitation.

## 2. Answer Evaluation Procedure

The original evaluation procedure was:

1. Add the 10 papers to `data/papers`.
2. Check that page numbers and quotes in the dataset match the PDF versions.
3. Run a trial using `python -m scripts.run_answer_evaluation --limit 3`.
4. Run the full evaluation using `python -m scripts.run_answer_evaluation`.
5. Score `manual_correctness` and `manual_citation_support` in `results.csv`.
6. Use the script's manual-scoring option when reviewing scored results.

Keep the model, chunking, and `top_k` fixed when comparing retrieval methods. Do not treat offline preview runs as LLM answer-generation evaluations.

## 3. Manual Scoring Rubric

| Score | Correctness | Citation support |
|---|---|---|
| 1 | Matches the reference answer | Cited pages support every claim |
| 0.5 | Partly correct or incomplete | Some claims are supported |
| 0 | Wrong, or abstains although the answer exists | Missing, invented, or unsupportive |

Open the cited page when scoring support. If possible, have both partners score a sample and discuss differences.

## 4. Automatic Metrics

| Metric | Meaning |
|---|---|
| `answer_f1` | Word overlap with the reference answer |
| `cited_gold_source` / `cited_gold_page` | Verified citation of the expected paper / page |
| `citation_validity` | Share of citations pointing to retrieved pages |
| `citation_coverage` | Share of sentences with a citation |
| `supported_sentence_rate` | Share of sentences passing the evidence check |
| `abstention_rate` | Share of full refusals |

`answer_f1` penalizes valid paraphrases and longer answers. Use manual scores for conclusions. Retrieval Recall@5 and MRR are separate tasks.

## 5. Completed Retrieval Evaluation

The retrieval experiment evaluated 40 questions across 10 academic papers using six configurations.

- Chunking: fixed-size and section-based
- Retrieval: keyword, semantic, and hybrid
- Top K: 5
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

| Chunking | Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---:|---:|---:|---:|
| Fixed-size | Keyword | 0.175 | 0.425 | 0.525 | 0.317 |
| Fixed-size | Semantic | 0.025 | 0.200 | 0.350 | 0.128 |
| Fixed-size | Hybrid | 0.100 | 0.375 | 0.475 | 0.240 |
| Section-based | Keyword | 0.675 | 0.975 | 0.975 | 0.808 |
| Section-based | Semantic | 0.450 | 0.600 | 0.700 | 0.535 |
| Section-based | Hybrid | 0.525 | 0.875 | 0.975 | 0.715 |

Section-based keyword retrieval achieved the highest MRR (0.808) and tied with section-based hybrid retrieval for the highest Recall@5 (0.975).

See [Retrieval Comparison](results/retrieval_comparison.md) for graphs, detailed analysis, and limitations.

## 6. Completed Answer Generation Pilot

A three-question pilot was completed using Ollama with `qwen2.5:3b`.

| Metric | Result |
|---|---:|
| Questions completed | 3 |
| Errors | 0 |
| Answer F1 | 0.132 |
| Cited expected source | 0.000 |
| Cited expected page | 0.000 |
| Citation validity | Not available |
| Citation coverage | 0.000 |
| Supported sentence rate | 1.000 |
| Abstention rate | 0.000 |
| Elapsed time | 35.96 seconds |

The pilot used section-based chunking, keyword retrieval, top K of 5, and an evidence threshold of 0.25.

The supported sentence rate does not establish answer correctness or citation reliability. The sample contains only three questions and is not a full answer-quality evaluation.

OpenAI, Ollama, and Offline Preview have not been compared in a controlled answer-generation experiment.

See [Answer Generation Evaluation](results/answer_generation_evaluation.md) for detailed results and limitations.

## 7. Evaluation Limitations

- The retrieval dataset contains 40 questions and 10 papers.
- The section-based chunking implementation may produce long sections that are truncated by the embedding model.
- The section parser may not recognize every heading format.
- Answer F1 measures word overlap and can penalize valid paraphrases.
- The evidence checker is a basic similarity-based mechanism and does not guarantee factual correctness.
- The answer-generation pilot is too small to support broad conclusions.
- Retrieval performance does not guarantee correct generated answers or reliable citations.
