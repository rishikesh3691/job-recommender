import streamlit as st
import pandas as pd
import pdfplumber
from model.bert_embeddings import get_bert_embedding
from model.word2vec_embeddings import train_word2vec, get_word2vec_embedding
from model.hybrid_model import hybrid_embedding
from utils.preprocessing import clean_text
from recommender import recommend_jobs

st.title("AI Job Recommendation System")

# Load dataset
jobs = pd.read_csv("data/jobs.csv")
job_titles = jobs['title'].tolist()
job_descs = jobs['description'].apply(clean_text).tolist()

# Train Word2Vec
corpus = [desc.split() for desc in job_descs]
w2v_model = train_word2vec(corpus)

# Precompute job embeddings
job_embeddings = []
for desc in job_descs:
    bert_vec = get_bert_embedding(desc)
    w2v_vec = get_word2vec_embedding(w2v_model, desc)
    job_embeddings.append(hybrid_embedding(bert_vec, w2v_vec))

# Resume upload
uploaded_file = st.file_uploader("Upload your resume", type=["pdf", "txt"])

if uploaded_file is not None:
    if uploaded_file.type == "application/pdf":
        with pdfplumber.open(uploaded_file) as pdf:
            resume_text = " ".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    else:
        resume_text = uploaded_file.read().decode("utf-8")

    st.write("✅ Resume uploaded successfully!")

    # Generate embedding for resume
    bert_vec = get_bert_embedding(resume_text)
    w2v_vec = get_word2vec_embedding(w2v_model, resume_text)
    user_embedding = hybrid_embedding(bert_vec, w2v_vec)

    # Recommend jobs
    recommendations = recommend_jobs(user_embedding, job_embeddings, job_titles)

    st.subheader("Top Job Recommendations")
    for job, score in recommendations:
        job_row = jobs.loc[jobs['title'] == job].iloc[0]

        st.markdown(f"**{job}**")
        st.write(f"📍 Location: {job_row['location']}")
        st.write(f"📊 Match Score: {score:.2f}")
        st.write(f"📝 Description: {job_row['description']}")

        if 'skills_required' in jobs.columns:
            st.write(f"🛠️ Skills Required: {job_row['skills_required']}")
        if 'education' in jobs.columns:
            st.write(f"🎓 Education: {job_row['education']}")
        if 'experience' in jobs.columns:
            st.write(f"💼 Experience: {job_row['experience']}")
        if 'relevance_score' in jobs.columns:
            st.write(f"⭐ Relevance Score: {job_row['relevance_score']}")

        st.write("---")
