# Day 1: Requirements Review and README Outline

Owner: Faviana

## Research question

How effectively can Retrieval-Augmented Generation provide accurate, evidence-based answers to questions about academic research papers?

## Requirements and where they are met

| ID | Requirement | Lead | Location |
|---|---|---|---|
| R1 | Collect 10-15 papers | Both | `../data/papers` (pending) |
| R2 | PDF extraction and cleaning | Chet | `../src/preprocessing/pdf_extractor.py` |
| R3 | Fixed-size and section-based chunking | Chet | `../src/preprocessing/text_chunker.py` |
| R4 | Keyword, embedding, and hybrid retrieval | Chet | `../src/retrieval` |
| R5 | Grounded LLM answers | Faviana | `../src/generation/answer_generator.py` |
| R6 | Citations and source references | Faviana (shared deliverable) | `src/generation/citations.py` |
| R7 | Sentence-level evidence checking | Faviana | `../src/evaluation/evidence_checker.py` |
| R8 | Streamlit interface | Faviana | `../app` |
| R9 | 30-40 evaluation questions | Chet | `../data/evaluation` |
| R10 | Answer accuracy and citation support | Faviana | `scripts/run_answer_evaluation.py` |
| R11 | Documentation | Shared; Day 13 Faviana | `../README.md` |

## Constraints

- State that retrieval and citations aim to *reduce* unsupported answers, not eliminate them.
- Keep the evidence checker simple (similarity or entailment); do not build another LLM.
- Never commit API keys.
- Follow the team workflow: issue, branch, draft pull request, peer review, merge.

## README outline

1. Project overview
2. Problem statement
3. Objectives
4. Methodology
5. Experimental research
6. Technologies
7. Project structure
8. Installation and setup
9. Usage
10. Citations and evidence checks
11. Troubleshooting
12. Team responsibilities
13. Expected outcomes, research question, limitations, status, contributors
