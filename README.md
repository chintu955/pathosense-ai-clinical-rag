$readme = @'
# PathoSense AI — Clinical Lab Report Triage & Citation-Backed RAG Engine

PathoSense AI is a modular clinical laboratory report triage and citation-backed Retrieval-Augmented Generation (RAG) system built with Python, FastAPI, Pydantic, ChromaDB, LangChain, Streamlit, and `google-genai`.

## Key Features
- **Structured Biomarker Extraction:** Extracts lab values, units, reference ranges, and flags out-of-range markers using schema-validated responses (`google-genai`).
- **Clinical Urgency Triage:** Classifies biomarker severity and overall urgency levels (`NORMAL`, `SOON`, `URGENT`, etc.) with transparent reasoning.
- **Citation-Backed RAG Pipeline:** Retrieves grounded clinical guidance from ChromaDB using embeddings (`all-MiniLM-L6-v2`) to reduce hallucinations.
- **REST API & Interactive UI:** Exposes `/health`, `/analyze-text`, and `/analyze-pdf` via FastAPI alongside a Streamlit frontend.
- **Containerized & Tested:** Verified with `tests/eval_metrics.py` and packaged with Docker for reproducible deployment.

## Evaluation Benchmarks (`tests/eval_metrics.py`)
- **Extracted Biomarkers:** `4/4 (100.0%)`
- **Triage Accuracy:** `4/4 (100.0%)`
- **Overall Urgency:** `SOON`
- **RAG Retrieval Hit:** `3/3 (100.0%)`

## Project Structure
```text
pathosense-ai-clinical-rag/
├── app/
│   ├── main.py          # FastAPI application & endpoints
│   └── ui.py            # Streamlit user interface
├── src/
│   ├── extractor.py     # Lab report biomarker extraction
│   ├── triage.py        # Urgency classification & triage logic
│   └── rag_pipeline.py  # Embeddings, ChromaDB & grounded retrieval
├── data/                # Clinical reference corpus & sample reports
├── tests/
│   └── eval_metrics.py  # Automated evaluation harness
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md