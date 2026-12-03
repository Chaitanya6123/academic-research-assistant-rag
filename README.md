# AI-Powered Academic Research Assistant Using RAG

An academic research assistant that uses Retrieval-Augmented Generation (RAG) to answer questions about research papers. The system retrieves relevant passages from PDF documents, generates answers using a selected language model, and provides source citations and sentence-level evidence checking.

## 1. Project Overview

Academic research papers often contain lengthy and technical information. Finding specific details across multiple papers can be time-consuming.

This project provides a question-answering system that allows users to ask questions about academic papers. Instead of relying only on a language model's existing knowledge, the system retrieves relevant passages from the documents and uses them as evidence when generating answers.

The application also supports different retrieval methods, chunking strategies, and answer-generation options so their behavior can be explored and evaluated.

## 2. Features

- Extract text and page information from academic PDF documents.
- Split documents using fixed-size or section-based chunking.
- Retrieve passages using keyword, semantic, or hybrid search.
- Generate answers using OpenAI or a locally running Ollama model.
- Use Offline Preview to display extractive answers without an LLM.
- Display source passages and page references.
- Check answer sentences against retrieved evidence.
- Configure the number of retrieved passages and evidence threshold.
- Evaluate retrieval and answer-generation performance.
- Display retrieval experiment results through comparison graphs.

## 3. System Architecture

The application follows this general workflow:

1. **PDF Extraction:** PyMuPDF extracts text and page information from academic papers.
2. **Chunking:** Extracted text is divided into fixed-size or section-based chunks.
3. **Embedding and Indexing:** Sentence Transformers generates embeddings, which are indexed using FAISS.
4. **Retrieval:** The system searches for relevant passages using keyword, semantic, or hybrid retrieval.
5. **Answer Generation:** Retrieved passages are provided to the selected answer generator.
6. **Citation Verification:** Source references are checked against the retrieved passages.
7. **Evidence Checking:** Answer sentences are compared with retrieved evidence to identify potentially unsupported statements.

## 4. Technologies

| Technology | Purpose |
|---|---|
| Python 3.12 | Main programming language |
| Streamlit | Web application interface |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| FAISS | Vector indexing and similarity search |
| pandas and NumPy | Data processing |
| scikit-learn | Evaluation utilities |
| OpenAI API | Cloud-based answer generation |
| Ollama | Local language model generation |
| matplotlib | Evaluation visualizations |
| pytest | Automated testing |
| Git and GitHub | Version control and collaboration |

## 5. Retrieval and Chunking Options

### Retrieval Methods

- **Keyword:** Searches for relevant passages using keyword matching.
- **Semantic:** Uses text embeddings to identify passages with similar meaning.
- **Hybrid:** Combines keyword and semantic retrieval.

### Chunking Strategies

- **Fixed-size:** Divides extracted text into chunks based on a fixed size.
- **Section-based:** Divides documents using detected section boundaries.

The Streamlit interface allows users to select the retrieval method, chunking strategy, and number of passages to retrieve.

## 6. Answer Generation Options

The application supports three generation modes:

| Mode | Description |
|---|---|
| OpenAI | Uses the OpenAI API to generate answers |
| Ollama (local) | Uses a locally running Ollama model |
| Offline Preview | Produces extractive answers from retrieved passages without an LLM |

OpenAI requires an API key. Ollama requires Ollama to be installed and a model to be available locally. Offline Preview does not require an LLM API key.

The default OpenAI model is `gpt-4o-mini`. The local model used in the answer-generation pilot was `qwen2.5:3b`.

## 7. Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Windows, macOS, or Linux
- An OpenAI API key if using OpenAI generation
- Ollama installed if using local generation

### Clone the Repository

```bash
git clone https://github.com/Chaitanya6123/academic-research-assistant-rag.git
cd academic-research-assistant-rag
```

### Create a Virtual Environment

On Windows:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Example configuration:

```env
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=5
EVIDENCE_THRESHOLD=0.25
```

Replace the placeholder API key with your own key if using OpenAI.

Never commit your actual `.env` file or API key to GitHub.

### Add Research Papers

Place text-based PDF research papers in:

```text
data/papers/
```

The application extracts and processes the PDFs when building the retrieval pipeline. Scanned image-only PDFs may require OCR before they can be used.

### Run the Application

From the project root, with the virtual environment activated:

```bash
streamlit run app/streamlit_app.py
```

Streamlit will provide a local URL where the application can be opened in a browser.

## 8. Evaluation and Experimental Results

The project evaluates retrieval quality using 40 questions across 10 academic research papers.

The retrieval experiment compares:

- Two chunking strategies: fixed-size and section-based.
- Three retrieval methods: keyword, semantic, and hybrid.
- Recall@1, Recall@3, Recall@5, and Mean Reciprocal Rank (MRR).

### Retrieval Results

| Chunking | Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---:|---:|---:|---:|
| Fixed-size | Keyword | 0.175 | 0.425 | 0.525 | 0.317 |
| Fixed-size | Semantic | 0.025 | 0.200 | 0.350 | 0.128 |
| Fixed-size | Hybrid | 0.100 | 0.375 | 0.475 | 0.240 |
| Section-based | Keyword | 0.675 | 0.975 | 0.975 | 0.808 |
| Section-based | Semantic | 0.450 | 0.600 | 0.700 | 0.535 |
| Section-based | Hybrid | 0.525 | 0.875 | 0.975 | 0.715 |

Section-based keyword retrieval achieved the highest MRR of 0.808. Section-based keyword and hybrid retrieval tied for the highest Recall@5 of 0.975.

### Retrieval Visualizations

The following graphs compare the retrieval configurations:

![MRR comparison](docs/results/figures/mrr_comparison.png)

![Recall comparison](docs/results/figures/recall_comparison.png)

![Chunking comparison](docs/results/figures/chunking_comparison.png)

See [the detailed retrieval comparison](docs/results/retrieval_comparison.md) for the experiment methodology, interpretation, and limitations.

### Answer Generation Pilot

A three-question pilot was completed using Ollama with `qwen2.5:3b`.

| Metric | Result |
|---|---:|
| Questions completed | 3 |
| Errors | 0 |
| Answer F1 | 0.132 |
| Supported sentence rate | 1.000 |
| Abstention rate | 0.000 |
| Elapsed time | 35.96 seconds |

This was a small pilot, not a full comparison of OpenAI, Ollama, and Offline Preview. The results should not be treated as proof of answer correctness or citation reliability.

See [the answer-generation evaluation](docs/results/answer_generation_evaluation.md) for more details.

### Evidence Threshold Calibration

The evidence checker uses a configurable threshold. Calibration compared 40 matching answer-evidence pairs against 1,440 unrelated pairs.

A threshold of 0.25 accepted 90.0% of matching pairs and 0.0% of unrelated pairs in this proxy test.

This calibration does not establish that the checker can detect every incorrect claim, especially when incorrect details come from the correct paper.

See [the evaluation guide](docs/evaluation_guide.md) for the full calibration results and evaluation procedures.

## 9. Running Tests and Evaluation Scripts

Run the automated test suite:

```bash
python -m pytest -q
```

Run retrieval evaluation:

```bash
python -m scripts.run_retrieval_evaluation
```

Run answer-generation evaluation:

```bash
python -m scripts.run_answer_evaluation
```

Run a smaller answer-evaluation trial:

```bash
python -m scripts.run_answer_evaluation --limit 3
```

Calibrate the evidence threshold:

```bash
python -m scripts.calibrate_evidence_threshold
```

Regenerate the retrieval comparison graphs:

```bash
python -m scripts.create_evaluation_visualizations
```

Evaluation scripts save their results under the `results/` directory.

## 10. Project Structure

```text
academic-research-assistant-rag/
|
|-- app/
|   |-- streamlit_app.py
|   |-- ui_helpers.py
|
|-- data/
|   |-- papers/                 # Academic PDF documents
|   |-- evaluation/             # Evaluation questions
|   |-- processed/              # Processed paper data
|
|-- docs/
|   |-- evaluation_guide.md
|   |-- final_review.md
|   |-- github_workflow.md
|   |-- requirements_review.md
|   |-- task_log.md
|   |-- results/
|       |-- retrieval_comparison.md
|       |-- answer_generation_evaluation.md
|       |-- figures/
|
|-- scripts/
|   |-- calibrate_evidence_threshold.py
|   |-- create_evaluation_visualizations.py
|   |-- run_answer_evaluation.py
|   |-- run_retrieval_evaluation.py
|   |-- test_llm_api.py
|
|-- src/
|   |-- config.py
|   |-- pipeline.py
|   |-- preprocessing/
|   |-- retrieval/
|   |-- generation/
|   |-- evaluation/
|
|-- tests/
|-- .env.example
|-- .gitignore
|-- requirements.txt
|-- README.md
```

## 11. Limitations

- Evaluation uses a relatively small dataset of 40 questions and 10 papers.
- Retrieval quality depends on PDF text extraction and chunking.
- Section-based chunking may not recognize every heading format.
- Long sections may be truncated by the embedding model.
- Answer F1 measures word overlap and may penalize valid paraphrases.
- Evidence checking uses similarity-based comparisons and does not guarantee factual correctness.
- The answer-generation pilot contains only three questions.
- Retrieval performance does not guarantee that generated answers are correct or that citations support every claim.
- Scanned PDFs may require OCR before processing.

## 12. Team Responsibilities

| Team Member | Responsibilities |
|---|---|
| Chet | Data collection, PDF preprocessing, chunking, retrieval methods, retrieval evaluation, and documentation |
| Faviana | LLM answer generation, citations, Streamlit interface, and answer evaluation |

Both team members contributed to integration, testing, documentation, and project development.

## 13. Research Question

**How effectively can Retrieval-Augmented Generation provide accurate, evidence-based answers to questions about academic research papers?**

## 14. Contributors

- Chet
- Faviana
