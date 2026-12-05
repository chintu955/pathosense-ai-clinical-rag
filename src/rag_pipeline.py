import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from prompts import CLINICAL_RAG_SYSTEM_PROMPT
from triage_engine import TriageReport

load_dotenv(override=True)

GUIDELINES_DIR = Path("data/clinical_guidelines")
CHROMA_DIR = Path("data/chroma_db")


def get_embedding_function() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def load_guideline_texts(guidelines_dir: Path = GUIDELINES_DIR) -> List[str]:
    texts: List[str] = []
    if not guidelines_dir.exists():
        return texts

    for file_path in guidelines_dir.glob("*.txt"):
        content = file_path.read_text(encoding="utf-8").strip()
        if content:
            texts.append(content)
    return texts


def build_or_load_vectorstore(persist_directory: Path = CHROMA_DIR) -> Chroma:
    embeddings = get_embedding_function()
    raw_docs = load_guideline_texts()
    if not raw_docs:
        raise FileNotFoundError(f"No .txt guideline files found in {GUIDELINES_DIR}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    docs = splitter.create_documents(raw_docs)

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=str(persist_directory),
    )
    return vectorstore


def generate_clinical_summary(triage_report: TriageReport, vectorstore: Chroma) -> str:
    abnormal_markers = [
        m for m in triage_report.triaged_biomarkers if m.status in ("LOW", "HIGH", "CRITICAL")
    ]

    if not abnormal_markers:
        return "All extracted biomarkers are within normal reference limits. Routine follow-up."

    query = "; ".join(
        f"{m.test_name} is {m.status} ({m.value} {m.unit}): {m.reason}"
        for m in abnormal_markers
    )

    retrieved_docs = vectorstore.similarity_search(query, k=3)
    context_block = "\n\n".join(doc.page_content for doc in retrieved_docs)

    user_prompt = f"""
Patient Age: {triage_report.patient_age}
Patient Gender: {triage_report.patient_gender}
Overall Urgency: {triage_report.overall_urgency}

Abnormal Findings:
{query}

Clinical Reference Context:
{context_block}

Provide a concise, citation-backed summary for the abnormal findings.
"""

    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=CLINICAL_RAG_SYSTEM_PROMPT,
            temperature=0.2,
        ),
    )
    return response.text or "No summary generated."


if __name__ == "__main__":
    from extractor import parse_lab_report
    from triage_engine import run_triage

    sample_report = """
    Patient Name: Ravi Kumar | Age: 42 | Gender: Male
    COMPLETE BLOOD COUNT (CBC)
    Hemoglobin: 9.2 g/dL (Ref: 13.0 - 17.0)
    Total WBC Count: 14500 cells/mcL (Ref: 4000 - 11000)
    Platelet Count: 180000 /mcL (Ref: 150000 - 450000)
    HbA1c: 7.8 % (Ref: < 5.7)
    """

    extracted = parse_lab_report(sample_report)
    triaged = run_triage(extracted)
    vs = build_or_load_vectorstore()
    summary = generate_clinical_summary(triaged, vs)
    print("\n--- CLINICAL RAG SUMMARY ---\n")
    print(summary)