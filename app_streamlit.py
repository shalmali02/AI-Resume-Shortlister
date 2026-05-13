# app_streamlit.py

import streamlit as st
import pandas as pd
from inference import rank_resumes
import docx
from PyPDF2 import PdfReader

st.set_page_config(page_title="AI Resume Shortlister", layout="wide")

# Custom styling
st.markdown("""
<style>
h1 {
    color: #2E8B57;
}
.stButton>button {
    background-color: #2E8B57;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Title and subtitle
st.title("🧠 AI Resume Shortlister — Matrusri Engineering College")
st.subheader("Smartly rank resumes based on your job description")

# Sidebar instructions
with st.sidebar:
    st.header("📘 How to Use")
    st.markdown("""
    1. Paste a job description.
    2. Upload resumes (.txt, .pdf, .docx, .csv).
    3. Choose how many candidates to shortlist.
    4. Click **Rank** to see results.
    """)

# JD input and candidate count
col1, col2 = st.columns([2, 1])
with col1:
    uploaded_jd = st.text_area('📄 Paste Job Description (JD)', height=200)
with col2:
    topk = st.number_input('🔢 Number of candidates to shortlist', min_value=1, max_value=50, value=10)

# Resume upload
uploaded_files = st.file_uploader(
    '📁 Upload candidate resumes (.txt, .pdf, .docx, .csv)',
    type=['txt', 'pdf', 'docx', 'csv'],
    accept_multiple_files=True
)

# Rank button logic
if st.button('Rank'):
    if not uploaded_jd:
        st.error('Please paste a Job Description (JD) before ranking.')
    else:
        if uploaded_files:
            resumes = []
            for f in uploaded_files:
                ext = f.name.split('.')[-1].lower()
                try:
                    if ext == 'txt':
                        content = f.read().decode('utf-8')
                    elif ext == 'pdf':
                        reader = PdfReader(f)
                        content = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
                    elif ext == 'docx':
                        doc = docx.Document(f)
                        content = "\n".join([para.text for para in doc.paragraphs])
                    elif ext == 'csv':
                        df_csv = pd.read_csv(f)
                        for _, row in df_csv.iterrows():
                            content = row.get('resume_text', '')
                            filename = row.get('filename', f.name)
                            resumes.append({'resume_text': content, 'filename': filename})
                        continue
                    else:
                        st.warning(f"Unsupported file type: {ext} — skipping {f.name}")
                        continue
                except Exception as e:
                    st.warning(f"Could not read {f.name}: {e}")
                    continue
                resumes.append({'resume_text': content, 'filename': f.name})
            df = pd.DataFrame(resumes)
        else:
            st.info('No resumes uploaded — using synthetic demo dataset.')
            df = pd.read_csv('synthetic_resumes.csv')
            st.write('Demo dataset example job (row 0):', df.loc[0, 'job_title'])

        with st.spinner('Computing embeddings and ranking (this may take a minute the first time)...'):
            top = rank_resumes(uploaded_jd, df, topk=topk)

        st.success(f"✅ Done — Top {topk} candidates:")
        for idx, row in top.iterrows():
            name = row.get('filename', f'Candidate_{idx+1}')
            st.markdown(f"**{idx+1}. {name} — Score: {row['score']:.3f}**")
            st.write(row['resume_text'][:400])
            st.write('---')

        # Optional: download button
        st.download_button(
            label="📥 Download Results as CSV",
            data=top.to_csv(index=False),
            file_name="ranked_resumes.csv",
            mime="text/csv"
        )
