import os
from typing import List, Optional
from pydantic import BaseModel, Field
from pypdf import PdfReader
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv(override=True)

# 1. Strict Schema Definition (Pydantic)
class Biomarker(BaseModel):
    test_name: str = Field(description="Name of the lab test, e.g., Hemoglobin, WBC Count, HbA1c")
    value: float = Field(description="Numeric result value")
    unit: str = Field(description="Unit of measurement, e.g., g/dL, cells/mcL, %")
    reference_range: Optional[str] = Field(default=None, description="Normal range printed on report")

class LabReportData(BaseModel):
    patient_age: Optional[int] = Field(default=None, description="Age of patient if available")
    patient_gender: Optional[str] = Field(default=None, description="Gender of patient if available")
    biomarkers: List[Biomarker] = Field(description="List of extracted lab test results")

# 2. PDF Text Reader
def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        full_text += (page.extract_text() or "") + "\n"
    return full_text

# 3. Structured Biomarker Extraction using google-genai SDK
def parse_lab_report(raw_text: str) -> LabReportData:
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    prompt = f"""
    You are a clinical pathology data extraction system.
    Extract the patient details and all numeric lab test results from the report below.
    Ensure exact numeric values and units are captured. Ignore non-numeric notes.

    Lab Report Text:
    {raw_text}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=LabReportData,
        ),
    )

    return LabReportData.model_validate_json(response.text)

# Quick Test Block
if __name__ == "__main__":
    sample_report = """
    Patient Name: Ravi Kumar | Age: 42 | Gender: Male
    COMPLETE BLOOD COUNT (CBC)
    Hemoglobin: 9.2 g/dL (Ref: 13.0 - 17.0)
    Total WBC Count: 14500 cells/mcL (Ref: 4000 - 11000)
    Platelet Count: 180000 /mcL (Ref: 150000 - 450000)
    HbA1c: 7.8 % (Ref: < 5.7)
    """
    result = parse_lab_report(sample_report)
    print(result.model_dump_json(indent=2))