import sys
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from extractor import extract_text_from_pdf, parse_lab_report
from triage_engine import run_triage, TriageReport
from rag_pipeline import build_or_load_vectorstore, generate_clinical_summary

app = FastAPI(
    title="PathoSense AI API",
    description="Clinical Lab Report Triage & Citation-Backed RAG Engine",
    version="0.1.0",
)

vectorstore = None


@app.on_event("startup")
def startup_event():
    global vectorstore
    vectorstore = build_or_load_vectorstore()


class AnalyzeTextRequest(BaseModel):
    report_text: str


class AnalysisResponse(BaseModel):
    triage: TriageReport
    clinical_summary: str


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "PathoSense AI"}


@app.post("/analyze-text", response_model=AnalysisResponse)
def analyze_report_text(payload: AnalyzeTextRequest):
    if not payload.report_text.strip():
        raise HTTPException(status_code=400, detail="report_text cannot be empty")
    if vectorstore is None:
        raise HTTPException(status_code=503, detail="Vectorstore not initialized")

    extracted = parse_lab_report(payload.report_text)
    triaged = run_triage(extracted)
    summary = generate_clinical_summary(triaged, vectorstore)

    return AnalysisResponse(triage=triaged, clinical_summary=summary)


@app.post("/analyze-pdf", response_model=AnalysisResponse)
async def analyze_report_pdf(
    file: UploadFile = File(...),
    extra_notes: Optional[str] = Form(default=None),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file")
    if vectorstore is None:
        raise HTTPException(status_code=503, detail="Vectorstore not initialized")

    temp_pdf = ROOT_DIR / "data" / "sample_reports" / f"temp_{file.filename}"
    temp_pdf.parent.mkdir(parents=True, exist_ok=True)
    content = await file.read()
    temp_pdf.write_bytes(content)

    try:
        raw_text = extract_text_from_pdf(str(temp_pdf))
        if extra_notes:
            raw_text += f"\nAdditional Notes:\n{extra_notes}"
        extracted = parse_lab_report(raw_text)
        triaged = run_triage(extracted)
        summary = generate_clinical_summary(triaged, vectorstore)
        return AnalysisResponse(triage=triaged, clinical_summary=summary)
    finally:
        if temp_pdf.exists():
            temp_pdf.unlink()