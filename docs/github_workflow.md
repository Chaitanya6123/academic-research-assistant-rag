# GitHub Workflow: Issues, Branches, and Draft Pull Requests

Nothing here has been pushed. Create each issue, then the branches in the order shown.

The branches are stacked because later code imports earlier code. Create each branch from the previous one, and set that branch as the draft PR's base. After peer review, merge in order into `main` (retarget each remaining PR to `main`).

Tasks sharing a file are grouped in one branch. Days 10, 12, and 14 stay open until real results exist, so their PRs say `Refs`, not `Closes`.

## Issues

- **[Faviana] Day 1: Review requirements and prepare README outline** (branch `faviana/01-requirements-review`)
- **[Faviana] Day 2: Set up environment, requirements.txt, and .env.example** (branch `faviana/02-environment`)
- **[Faviana] Day 3: Test LLM API and create answer-generation template** (branch `faviana/04-answer-generation`)
- **[Faviana] Day 4: Develop prompt and answer-generation function** (branch `faviana/04-answer-generation`)
- **[Faviana] Day 5: Implement citation formatting and source references** (branch `faviana/03-citations`)
- **[Faviana] Day 6: Begin Streamlit interface template** (branch `faviana/07-streamlit`)
- **[Faviana] Day 7: Connect LLM generation to retrieved passages** (branch `faviana/06-pipeline`)
- **[Faviana] Day 8: Connect Streamlit interface to RAG pipeline** (branch `faviana/07-streamlit`)
- **[Faviana] Day 9: Implement sentence-level evidence checking** (branch `faviana/05-evidence-checking`)
- **[Faviana] Day 10: Test answer accuracy and citation support** (branch `faviana/08-evaluation`)
- **[Faviana] Day 11: Complete interface and citation display** (branch `faviana/07-streamlit`)
- **[Faviana] Day 12: Compare answer quality across retrieval approaches** (branch `faviana/08-evaluation`)
- **[Faviana] Day 13: Fix bugs and update README** (branch `faviana/09-docs-review`)
- **[Faviana] Day 14: Review interface, documentation, and results** (branch `faviana/09-docs-review`)

## Day 1: Requirements review and README outline

```bash
git switch -c faviana/01-requirements-review main
git add docs/faviana/requirements_review.md
git commit -m "Day 1: Requirements review and README outline"
git push -u origin faviana/01-requirements-review
gh pr create --draft --base main --title "Day 1: Requirements review and README outline" --body "Records the project requirements, constraints, ownership, and README outline. Closes #ISSUE_FOR_DAY_1"
```

## Day 2: Environment and configuration

```bash
git switch -c faviana/02-environment faviana/01-requirements-review
git add requirements.txt .env.example src/config.py
git commit -m "Day 2: Environment and configuration"
git push -u origin faviana/02-environment
gh pr create --draft --base faviana/01-requirements-review --title "Day 2: Environment and configuration" --body "Adds minimum dependency versions, documents settings, and loads them safely from .env. Closes #ISSUE_FOR_DAY_2"
```

## Day 5: Citation formatting and source references

```bash
git switch -c faviana/03-citations faviana/02-environment
git add src/generation/citations.py tests/test_citations.py
git commit -m "Day 5: Citation formatting and source references"
git push -u origin faviana/03-citations
gh pr create --draft --base faviana/02-environment --title "Day 5: Citation formatting and source references" --body "Parses LLM citations, verifies them against retrieved pages, numbers references, and flags invalid ones. Closes #ISSUE_FOR_DAY_5"
```

## Days 3-4: LLM API test, prompt, and answer function

```bash
git switch -c faviana/04-answer-generation faviana/03-citations
git add src/generation/prompts.py src/generation/answer_generator.py scripts/__init__.py scripts/test_llm_api.py
git commit -m "Days 3-4: LLM API test, prompt, and answer function"
git push -u origin faviana/04-answer-generation
gh pr create --draft --base faviana/03-citations --title "Days 3-4: LLM API test, prompt, and answer function" --body "Moves the prompt into a template, adds error handling and citation results, and adds an API connectivity check. Closes #ISSUE_FOR_DAY_3, Closes #ISSUE_FOR_DAY_4"
```

## Day 9: Sentence-level evidence checking

```bash
git switch -c faviana/05-evidence-checking faviana/04-answer-generation
git add src/evaluation/evidence_checker.py src/evaluation/text_utils.py scripts/calibrate_evidence_threshold.py tests/test_evidence_splitting.py
git commit -m "Day 9: Sentence-level evidence checking"
git push -u origin faviana/05-evidence-checking
gh pr create --draft --base faviana/04-answer-generation --title "Day 9: Sentence-level evidence checking" --body "Fixes sentence splitting, improves similarity matching, flags unmatched numbers, and calibrates the threshold. Closes #ISSUE_FOR_DAY_9"
```

## Day 7: Connect LLM generation to retrieved passages

```bash
git switch -c faviana/06-pipeline faviana/05-evidence-checking
git add src/pipeline.py src/generation/offline_generator.py tests/test_pipeline.py tests/test_api_handling.py
git commit -m "Day 7: Connect LLM generation to retrieved passages"
git push -u origin faviana/06-pipeline
gh pr create --draft --base faviana/05-evidence-checking --title "Day 7: Connect LLM generation to retrieved passages" --body "Connects extraction, chunking, retrieval, generation, and checks; adds a keyword fallback and offline preview. Closes #ISSUE_FOR_DAY_7"
```

## Days 6, 8, 11: Streamlit interface and citation display

```bash
git switch -c faviana/07-streamlit faviana/06-pipeline
git add app/streamlit_app.py app/ui_helpers.py tests/test_streamlit_app.py
git commit -m "Days 6, 8, 11: Streamlit interface and citation display"
git push -u origin faviana/07-streamlit
gh pr create --draft --base faviana/06-pipeline --title "Days 6, 8, 11: Streamlit interface and citation display" --body "Connects the interface to the pipeline with references, passage and evidence tabs, uploads, history, and report download. Closes #ISSUE_FOR_DAY_6, Closes #ISSUE_FOR_DAY_8, Closes #ISSUE_FOR_DAY_11"
```

## Days 10 and 12: Answer evaluation across retrieval methods

```bash
git switch -c faviana/08-evaluation faviana/07-streamlit
git add src/evaluation/answer_evaluation.py scripts/run_answer_evaluation.py tests/test_answer_evaluation.py docs/faviana/evaluation_guide.md
git commit -m "Days 10 and 12: Answer evaluation across retrieval methods"
git push -u origin faviana/08-evaluation
gh pr create --draft --base faviana/07-streamlit --title "Days 10 and 12: Answer evaluation across retrieval methods" --body "Adds automatic metrics, a manual scoring rubric, and per-method comparison. Experimental results are still pending. Refs #ISSUE_FOR_DAY_10, Refs #ISSUE_FOR_DAY_12"
```

## Days 13-14: README update and final review

```bash
git switch -c faviana/09-docs-review faviana/08-evaluation
git add README.md docs/faviana/task_log.md docs/faviana/final_review.md docs/faviana/github_workflow.md
git commit -m "Days 13-14: README update and final review"
git push -u origin faviana/09-docs-review
gh pr create --draft --base faviana/08-evaluation --title "Days 13-14: README update and final review" --body "Updates installation and usage instructions and records fixes, verification, and open items. Closes #ISSUE_FOR_DAY_13, Refs #ISSUE_FOR_DAY_14"
```
