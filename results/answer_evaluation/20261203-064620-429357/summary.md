# Answer Quality by Retrieval Method

- offline: False
- generator: ollama
- model: qwen2.5:3b
- embedding_model: sentence-transformers/all-MiniLM-L6-v2
- chunking: section_based
- top_k: 5
- questions: 3
- evidence_threshold: 0.25
- missing_papers: []
- questions_sha256: 8e544c83e9bb1416

| Metric | Keyword |
|---|---|
| questions | 3 |
| completed | 3 |
| errors | 0 |
| abstention_rate | 0.000 |
| answer_f1 | 0.132 |
| cited_gold_source | 0.000 |
| cited_gold_page | 0.000 |
| citation_validity | n/a |
| citation_coverage | 0.000 |
| supported_sentence_rate | 1.000 |
| elapsed_seconds | 35.955 |
