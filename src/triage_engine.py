from typing import List, Literal
from pydantic import BaseModel
from extractor import LabReportData, Biomarker

TriageStatus = Literal["NORMAL", "LOW", "HIGH", "CRITICAL", "UNKNOWN"]

class TriagedBiomarker(BaseModel):
    test_name: str
    value: float
    unit: str
    status: TriageStatus
    reason: str

class TriageReport(BaseModel):
    patient_age: int | None
    patient_gender: str | None
    overall_urgency: Literal["ROUTINE", "SOON", "CRITICAL"]
    triaged_biomarkers: List[TriagedBiomarker]

def classify_biomarker(marker: Biomarker, gender: str | None = None) -> TriagedBiomarker:
    name = marker.test_name.lower()
    val = marker.value
    g = (gender or "").lower()

    # Hemoglobin (g/dL)
    if "hemoglobin" in name or "hb" == name.strip():
        normal_low = 12.0 if "fem" in g else 13.0
        normal_high = 16.0 if "fem" in g else 17.0
        if val < 7.0:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="CRITICAL", reason=f"Severely low hemoglobin (< 7.0 g/dL); needs urgent evaluation."
            )
        if val < normal_low:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="LOW", reason=f"Below reference lower limit ({normal_low} g/dL)."
            )
        if val > 20.0:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="CRITICAL", reason=f"Critically high hemoglobin (> 20.0 g/dL)."
            )
        if val > normal_high:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="HIGH", reason=f"Above reference upper limit ({normal_high} g/dL)."
            )
        return TriagedBiomarker(
            test_name=marker.test_name, value=val, unit=marker.unit,
            status="NORMAL", reason="Within expected reference range."
        )

    # WBC Count (cells/mcL)
    if "wbc" in name or "leukocyte" in name:
        if val < 2000 or val > 30000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="CRITICAL", reason="Critical WBC count; urgent clinical review recommended."
            )
        if val < 4000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="LOW", reason="Below standard lower limit (4000 cells/mcL)."
            )
        if val > 11000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="HIGH", reason="Above standard upper limit (11000 cells/mcL); may indicate infection or inflammation."
            )
        return TriagedBiomarker(
            test_name=marker.test_name, value=val, unit=marker.unit,
            status="NORMAL", reason="Within expected reference range."
        )

    # Platelet Count (/mcL)
    if "platelet" in name:
        if val < 50000 or val > 1000000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="CRITICAL", reason="Critical platelet count; immediate medical assessment advised."
            )
        if val < 150000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="LOW", reason="Below standard lower limit (150,000 /mcL)."
            )
        if val > 450000:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="HIGH", reason="Above standard upper limit (450,000 /mcL)."
            )
        return TriagedBiomarker(
            test_name=marker.test_name, value=val, unit=marker.unit,
            status="NORMAL", reason="Within expected reference range."
        )

    # HbA1c (%)
    if "hba1c" in name or "a1c" in name:
        if val >= 6.5:
            status: TriageStatus = "CRITICAL" if val >= 10.0 else "HIGH"
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status=status, reason="In diabetic range (>= 6.5%); glycemic review advised."
            )
        if val >= 5.7:
            return TriagedBiomarker(
                test_name=marker.test_name, value=val, unit=marker.unit,
                status="HIGH", reason="In prediabetic range (5.7% - 6.4%)."
            )
        return TriagedBiomarker(
            test_name=marker.test_name, value=val, unit=marker.unit,
            status="NORMAL", reason="Within normal range (< 5.7%)."
        )

    return TriagedBiomarker(
        test_name=marker.test_name, value=val, unit=marker.unit,
        status="UNKNOWN", reason="No rule configured yet for this biomarker."
    )

def run_triage(report: LabReportData) -> TriageReport:
    triaged = [classify_biomarker(m, report.patient_gender) for m in report.biomarkers]
    statuses = {item.status for item in triaged}

    if "CRITICAL" in statuses:
        urgency = "CRITICAL"
    elif "LOW" in statuses or "HIGH" in statuses:
        urgency = "SOON"
    else:
        urgency = "ROUTINE"

    return TriageReport(
        patient_age=report.patient_age,
        patient_gender=report.patient_gender,
        overall_urgency=urgency,
        triaged_biomarkers=triaged,
    )

if __name__ == "__main__":
    from extractor import parse_lab_report

    sample_report = """
    Patient Name: Ravi Kumar | Age: 42 | Gender: Male
    COMPLETE BLOOD COUNT (CBC)
    Hemoglobin: 9.2 g/dL (Ref: 13.0 - 17.0)
    Total WBC Count: 14500 cells/mcL (Ref: 4000 - 11000)
    Platelet Count: 180000 /mcL (Ref: 150000 - 450000)
    HbA1c: 7.8 % (Ref: < 5.7)
    """
    extracted = parse_lab_report(sample_report)
    triage_result = run_triage(extracted)
    print(triage_result.model_dump_json(indent=2))