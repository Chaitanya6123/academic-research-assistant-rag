# Retrieval Evaluation Results

## 1. Experiment Overview

The retrieval experiment compares two document chunking strategies and three retrieval methods.

- Academic papers: 10
- Evaluation questions: 40
- Retrieval configurations: 6
- Maximum retrieved chunks: 5
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`

### Chunking strategies

- **Fixed-size:** Divides extracted document text into chunks of a configured size.
- **Section-based:** Divides document text using detected document sections.

### Retrieval methods

- **Keyword:** Searches using lexical term matching.
- **Semantic:** Uses text embeddings to find semantically similar passages.
- **Hybrid:** Combines keyword and semantic retrieval.

## 2. Evaluation Metrics

| Metric | Description |
|---|---|
| Recall@1 | Relevant-page recall among the first retrieved chunk |
| Recall@3 | Relevant-page recall among the first three retrieved chunks |
| Recall@5 | Relevant-page recall among the first five retrieved chunks |
| MRR | Mean Reciprocal Rank of the first relevant retrieved chunk |

Recall is measured at the page level. MRR evaluates how highly the first relevant chunk is ranked. Higher values indicate better retrieval performance.

## 3. Results

### Retrieval metrics

| Chunking | Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---:|---:|---:|---:|
| Fixed-size | Keyword | 0.175 | 0.425 | 0.525 | 0.317 |
| Fixed-size | Semantic | 0.025 | 0.200 | 0.350 | 0.128 |
| Fixed-size | Hybrid | 0.100 | 0.375 | 0.475 | 0.240 |
| Section-based | Keyword | 0.675 | 0.975 | 0.975 | 0.808 |
| Section-based | Semantic | 0.450 | 0.600 | 0.700 | 0.535 |
| Section-based | Hybrid | 0.525 | 0.875 | 0.975 | 0.715 |

### MRR comparison

![MRR comparison](figures/mrr_comparison.png)

### Recall comparison

![Recall comparison](figures/recall_comparison.png)

### Chunking strategy comparison

![Chunking strategy comparison](figures/chunking_comparison.png)

## 4. Results Analysis

Section-based keyword retrieval achieved the highest MRR of 0.808 and a Recall@5 of 0.975. It also achieved a Recall@1 of 0.675, meaning relevant pages were frequently found in the first retrieved result.

Section-based hybrid retrieval also achieved a Recall@5 of 0.975, but its MRR was lower at 0.715. This indicates that keyword retrieval generally ranked the first relevant result higher in this experiment.

Section-based semantic retrieval achieved an MRR of 0.535 and Recall@5 of 0.700. All three section-based configurations performed better than their corresponding fixed-size configurations on the reported metrics.

The results suggest that section-based chunking was more effective for this dataset. Preserving document sections may help keep related information together during retrieval.

## 5. Limitations

- The experiment uses 40 manually prepared questions and 10 papers. Results may differ with a larger or more diverse dataset.
- Section-based chunking can produce long chunks. The embedding model may truncate long inputs, which could affect semantic and hybrid retrieval.
- The section parser may not recognize every heading format, including some numbered headings.
- The experiment measures retrieval against manually identified relevant pages. It does not establish that generated answers are factually correct.
- Results depend on the selected embedding model, retrieval implementation, and evaluation dataset.

## 6. Conclusion

For this dataset, section-based keyword retrieval achieved the strongest overall retrieval performance, with the highest MRR and a tie for the highest Recall@5. Section-based hybrid retrieval also achieved strong recall. These findings support using section-based chunking as the preferred configuration for the current prototype, while recognizing that further evaluation is needed before generalizing the results.
