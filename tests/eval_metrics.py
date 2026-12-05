import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from extractor import parse_lab_report
from triage_engine import run_triage
from rag_pipeline import build_or_load_vectorstore


def evaluate_pipeline() -> None:
    sample_report = """
    Patient Name: Ravi Kumar | Age: 42 | Gender: Male
    COMPLETE BLOOD COUNT (CBC)
    Hemoglobin: 9.2 g/dL (Ref: 13.0 - 17.0)
    Total WBC Count: 14500 cells/mcL (Ref: 4000 - 11000)
    Platelet Count: 180000 /mcL (Ref: 150000 - 450000)
    HbA1c: 7.8 % (Ref: < 5.7)
    """

    expected_statuses = {
        "hemoglobin": "LOW",
        "wbc": "HIGH",
        "platelet": "NORMAL",
        "hba1c": "HIGH",
    }

    extracted = parse_lab_report(sample_report)
    triaged = run_triage(extracted)
    vectorstore = build_or_load_vectorstore()

    # 1. Extraction count check
    expected_count = len(expected_statuses)
    actual_count = len(extracted.biomarkers)
    extraction_rate = min(actual_count / expected_count, 1.0) * 100

    # 2. Triage accuracy check
    correct_triage = 0
    for marker in triaged.triaged_biomarkers:
        name_lower = marker.test_name.lower()
        for key, expected_status in expected_statuses.items():
            if key in name_lower:
                if marker.status == expected_status:
                    correct_triage += 1
                break

    triage_accuracy = (correct_triage / expected_count) * 100

    # 3. Retrieval hit check on abnormal markers
    abnormal = [m for m in triaged.triaged_biomarkers if m.status in ("LOW", "HIGH", "CRITICAL")]
    hits = 0
    for marker in abnormal:
        docs = vectorstore.similarity_search(f"{marker.test_name} {marker.reason}", k=2)
        if docs and any(len(d.page_content.strip()) > 20 for d in docs):
            hits += 1

    retrieval_hit_rate = (hits / len(abnormal) * 100) if abnormal else 100.0

    print("=== PathoSense AI Evaluation Report ===")
    print(f"Extracted Biomarkers : {actual_count}/{expected_count} ({extraction_rate:.1f}%)")
    print(f"Triage Accuracy      : {correct_triage}/{expected_count} ({triage_accuracy:.1f}%)")
    print(f"Overall Urgency      : {triaged.overall_urgency}")
    print(f"RAG Retrieval Hit    : {hits}/{len(abnormal)} ({retrieval_hit_rate:.1f}%)")


if __name__ == "__main__":
    evaluate_pipeline()