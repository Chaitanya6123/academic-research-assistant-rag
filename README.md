\# AI-Powered Academic Research Assistant Using RAG



An AI-powered academic research assistant that uses Retrieval-Augmented Generation (RAG) to answer questions about academic research papers using retrieved evidence and source citations.



\## 1. Project Overview



Academic research papers often contain lengthy and complex information. Finding specific details across multiple papers can be time-consuming for students and researchers.



This project aims to develop a research assistant that allows users to ask questions about academic papers and receive answers grounded in the original documents.



The system retrieves relevant passages from research papers, provides them as context to a Large Language Model (LLM), and generates answers with references to the original sources.



\## 2. Problem Statement



General-purpose AI systems can produce inaccurate or unsupported answers when responding to questions about academic research.



This project investigates whether Retrieval-Augmented Generation can improve the accuracy, traceability, and usefulness of academic question answering.



\## 3. Project Objectives



\- Collect and process open-access academic research papers.

\- Extract and preprocess text from PDF documents.

\- Implement keyword-based, embedding-based, and hybrid retrieval.

\- Compare fixed-size and section-based document chunking.

\- Generate evidence-based answers using an LLM.

\- Provide citations linking answers to relevant source passages.

\- Implement a basic sentence-level evidence checking mechanism.

\- Evaluate retrieval quality, answer correctness, and citation support.



\## 4. Proposed Methodology



The project follows these stages:



1\. \*\*Data Collection:\*\* Gather 10–15 open-access academic research papers.

2\. \*\*Text Extraction:\*\* Extract text from PDF documents using PyMuPDF.

3\. \*\*Preprocessing:\*\* Clean extracted text and divide it into manageable chunks.

4\. \*\*Embedding and Indexing:\*\* Generate vector embeddings using Sentence Transformers.

5\. \*\*Retrieval:\*\* Implement keyword, embedding-based, and hybrid search.

6\. \*\*Answer Generation:\*\* Pass retrieved passages to an LLM to generate grounded answers.

7\. \*\*Citation and Evidence Checking:\*\* Display source references and flag potentially unsupported answer sentences.

8\. \*\*Evaluation:\*\* Compare retrieval and answer quality using a predefined evaluation dataset.



\## 5. Experimental Research



The project will investigate the following comparisons:



\### Retrieval Methods

\- Keyword-based retrieval

\- Embedding-based retrieval

\- Hybrid retrieval



\### Chunking Strategies

\- Fixed-size chunking

\- Section-based chunking



\### Evaluation

\- Retrieval Recall@5

\- Mean Reciprocal Rank (MRR)

\- Answer correctness

\- Citation support

\- Sentence-level evidence checking



A manually prepared dataset of approximately 30–40 questions will be used for experimental evaluation.



\## 6. Technologies and Tools



| Technology | Purpose |

|---|---|

| Python | Main programming language |

| pandas | Data processing and analysis |

| PyMuPDF | PDF text extraction |

| Sentence Transformers | Text embeddings |

| FAISS / Chroma | Vector indexing and retrieval |

| LLM API | Answer generation |

| Streamlit | User interface |

| Git and GitHub | Version control and collaboration |



\## 7. Project Structure



```text

academic-research-assistant-rag/

│

├── app/                    # Streamlit application

│

├── data/

│   ├── papers/             # Original academic PDFs

│   └── processed/          # Extracted and processed data

│

├── src/

│   ├── preprocessing/      # PDF extraction and chunking

│   ├── retrieval/          # Search and retrieval methods

│   ├── generation/         # LLM answer generation

│   └── evaluation/         # Evaluation metrics and experiments

│

├── tests/                  # Project tests

│

├── .env.example            # Environment configuration template

├── .gitignore

├── requirements.txt

└── README.md

```



## 8. Installation and Setup

### Prerequisites

- Python 3.12.10 (recommended and tested)
- Git
- An LLM API key for answer generation

### Clone the Repository

```bash
git clone https://github.com/Chaitanya6123/academic-research-assistant-rag.git
cd academic-research-assistant-rag
```

### Create a Virtual Environment

On Windows:

```powershell
py -3.12 -m venv .venv
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
```

### Environment Configuration

Create a `.env` file in the project root using `.env.example` as a template.

Add your own API key and configuration values. Never commit your actual API key or `.env` file to GitHub.



\## 9. Team Responsibilities



| Team Member | Responsibilities |

|---|---|

| Chet | Data collection, PDF preprocessing, chunking, retrieval methods, and retrieval evaluation |

| Faviana | LLM answer generation, citations, Streamlit interface, and answer evaluation |



Both members will collaborate on integration, testing, documentation, and final presentation.



\## 10. Expected Outcomes



\- A functional academic research assistant prototype.

\- Answers supported by references to relevant academic passages.

\- Comparisons of different retrieval and chunking strategies.

\- Evaluation results for retrieval quality and answer correctness.

\- An analysis of the reliability and limitations of RAG systems.



\## 11. Research Question



\*\*How effectively can Retrieval-Augmented Generation provide accurate, evidence-based answers to questions about academic research papers?\*\*



\## 12. Project Limitations



Retrieval-Augmented Generation does not guarantee completely accurate answers or eliminate hallucinations.



The quality of generated answers depends on document extraction, chunking, retrieval relevance, and the language model itself.



The project will investigate these limitations through experimental evaluation.



\## 13. Project Status



Currently in the initial repository setup and development stage.



Implementation progress and experimental findings will be documented as development continues.



\## 14. Contributors



\- Chet

\- Faviana

