# Answer Generation Evaluation Results

## 1. Experiment Overview

A small pilot evaluation was conducted to examine answer generation using the local Ollama model.

| Setting | Value |
|---|---|
| Generator | Ollama |
| Model | `qwen2.5:3b` |
| Questions | 3 |
| Chunking strategy | Section-based |
| Retrieval method | Keyword |
| Top K | 5 |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Evidence threshold | 0.25 |

All three questions completed without generation errors.

## 2. Results

| Metric | Result |
|---|---:|
| Questions completed | 3 / 3 |
| Errors | 0 |
| Answer F1 | 0.132 |
| Cited expected source | 0.000 |
| Cited expected page | 0.000 |
| Citation validity | Not available |
| Citation coverage | 0.000 |
| Supported sentence rate | 1.000 |
| Abstention rate | 0.000 |
| Elapsed time | 35.96 seconds |

Average generation and evaluation time was approximately 12 seconds per question.

## 3. Interpretation

The pilot completed all three questions without errors. However, the answer F1 score was low, indicating limited word overlap with the reference answers.

No expected gold sources or pages were cited, and citation coverage was zero. The supported sentence rate was 1.0, meaning all evaluated answer sentences passed the implemented evidence check.

These measurements assess different properties. Passing the evidence check does not establish that an answer contains the expected information or cites the correct source. The results therefore do not demonstrate reliable answer correctness or citation quality.

## 4. Generation Options

The application provides three answer-generation options:

- **OpenAI:** Uses the configured OpenAI API model. A valid API key is required.
- **Ollama:** Uses a locally running language model, such as `qwen2.5:3b`.
- **Offline Preview:** Extracts relevant sentences from retrieved evidence without using a language model. It is intended as a preview, not equivalent to generated answers.

Only the Ollama configuration described above has a recorded answer-generation evaluation result in this experiment. OpenAI and Offline Preview have not been evaluated in a controlled comparison using the same answer-quality dataset.

## 5. Limitations

- Only three questions were evaluated. This is a pilot, not a statistically reliable answer-quality experiment.
- The results cover one local model and one retrieval configuration.
- Automatic answer F1 can penalize correct paraphrases because it relies on word overlap.
- The evidence checker is a basic similarity-based mechanism and does not guarantee factual correctness.
- Citation coverage and expected-page citation results show that citation quality remains an area for improvement.
- No controlled comparison between OpenAI, Ollama, and Offline Preview has been completed.

## 6. Conclusion

The Ollama pilot demonstrates that local answer generation can run within the application and complete the tested questions. However, the low answer F1 and missing expected citations show that answer quality and citation reliability require further work. Larger evaluations and manual scoring would be necessary to draw stronger conclusions.
