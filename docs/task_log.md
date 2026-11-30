# Faviana Task Log (Days 1-14)

Run commands from the repository root.

| Day | Task | Deliverables | Verify with | Status |
|---|---|---|---|---|
| 1 | Review requirements, README outline | `requirements_review.md` | Read the document | Done |
| 2 | Environment, requirements, `../.env.example` | `../requirements.txt`, `../.env.example`, `src/config.py` | `pip install -r requirements.txt` | Done |
| 3 | Test LLM API, answer template | `scripts/test_llm_api.py`, `src/generation/prompts.py` | `python -m scripts.test_llm_api` | Code done; **run with a real key** |
| 4 | Prompt and answer function | `prompts.py`, `answer_generator.py` | `pytest tests/test_answer_generator.py tests/test_api_handling.py` | Done |
| 5 | Citation formatting and references | `src/generation/citations.py` | `pytest tests/test_citations.py` | Done |
| 6 | Streamlit template | `../app/streamlit_app.py` | `streamlit run app/streamlit_app.py` | Done |
| 7 | Connect LLM to retrieved passages | `src/pipeline.py` | `pytest tests/test_pipeline.py` | Done |
| 8 | Connect interface to pipeline | `../app/streamlit_app.py`, `../app/ui_helpers.py` | `pytest tests/test_streamlit_app.py` | Done |
| 9 | Sentence-level evidence checking | `evidence_checker.py`, `text_utils.py` | `pytest tests/test_evidence_checker.py tests/test_evidence_splitting.py` | Done |
| 10 | Test accuracy and citation support | `answer_evaluation.py`, `run_answer_evaluation.py` | `pytest tests/test_answer_evaluation.py` | Tooling done; **experiment pending** |
| 11 | Complete interface and citation display | Numbered references, passage and evidence tabs, uploads, history, download | Manual walkthrough | Done |
| 12 | Compare answers across retrieval methods | Per-method summary table | `python -m scripts.run_answer_evaluation` | Tooling done; **experiment pending** |
| 13 | Fix bugs, update README | See below; `../README.md` | `python -m pytest` | Done |
| 14 | Review interface, docs, results | `final_review.md` | Read the checklist | Interface and docs reviewed; **results pending** |

## Day 13: Bugs fixed

| Problem | Fix |
|---|---|
| Sentence splitter broke citations at `p. 3` and at `et al.` | Protect citations and abbreviations before splitting |
| Common words could count as evidence | Ignore English stop words |
| Long passages diluted similarity | Compare with short spans as well as whole passages |
| Newer models may reject `temperature` | Retry once without it |
| Raw API errors and empty replies reached the caller | Raise readable `AnswerGenerationError` |
| Placeholder API key was accepted | Treat it as not configured |
| README showed stray backslashes | Cleaned formatting |

## Behavior changes to note in review

- Default evidence threshold changed from 0.15 to 0.25 (see the evaluation guide).
- The answer result now also includes `citations`, `references`, `formatted_answer`, and `invalid_count`. Existing keys are unchanged.
