import sys
from pathlib import Path
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from extractor import extract_text_from_pdf, parse_lab_report
from triage_engine import run_triage
from rag_pipeline import build_or_load_vectorstore, generate_clinical_summary

st.set_page_config(page_title="PathoSense AI", page_icon="🩺", layout="wide")

st.title("PathoSense AI")
st.caption("Clinical Lab Report Triage & Citation-Backed RAG Engine")

@st.cache_resource
def load_rag_store():
    return build_or_load_vectorstore()

try:
    vectorstore = load_rag_store()
except Exception as e:
    st.error(f"Failed to initialize RAG knowledge base: {e}")
    st.stop()

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("1. Lab Report Input")
    input_mode = st.radio("Choose input method:", ["Paste Report Text", "Upload PDF Report"])

    default_report = """Patient Name: Ravi Kumar | Age: 42 | Gender: Male
COMPLETE BLOOD COUNT (CBC)
Hemoglobin: 9.2 g/dL (Ref: 13.0 - 17.0)
Total WBC Count: 14500 cells/mcL (Ref: 4000 - 11000)
Platelet Count: 180000 /mcL (Ref: 150000 - 450000)
HbA1c: 7.8 % (Ref: < 5.7)"""

    report_text = ""

    if input_mode == "Paste Report Text":
        report_text = st.text_area("Enter lab report text:", value=default_report, height=220)
    else:
        uploaded_file = st.file_uploader("Upload a pathology PDF", type=["pdf"])
        if uploaded_file is not None:
            temp_path = ROOT_DIR / "data" / "sample_reports" / f"ui_{uploaded_file.name}"
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path.write_bytes(uploaded_file.getvalue())
            try:
                report_text = extract_text_from_pdf(str(temp_path))
                st.text_area("Extracted PDF Text Preview:", value=report_text, height=180)
            finally:
                if temp_path.exists():
                    temp_path.unlink()

    analyze_btn = st.button("Analyze Report", type="primary", use_container_width=True)

with col2:
    st.subheader("2. Triage & Clinical RAG Summary")
    if analyze_btn:
        if not report_text.strip():
            st.warning("Please provide lab report text or upload a valid PDF.")
        else:
            with st.spinner("Extracting biomarkers, triaging risks, and querying guidelines..."):
                extracted = parse_lab_report(report_text)
                triage_result = run_triage(extracted)
                summary = generate_clinical_summary(triage_result, vectorstore)

            st.markdown(f"**Overall Urgency:** `{triage_result.overall_urgency}`")
            st.markdown(
                f"**Patient:** Age `{triage_result.patient_age or 'N/A'}` | "
                f"Gender `{triage_result.patient_gender or 'N/A'}`"
            )

            rows = [
                {
                    "Test": m.test_name,
                    "Value": f"{m.value} {m.unit}",
                    "Status": m.status,
                    "Triage Note": m.reason,
                }
                for m in triage_result.triaged_biomarkers
            ]
            st.table(rows)

            st.markdown("### Clinical Reference Summary")
            st.markdown(summary)