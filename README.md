# AI Job Recommendation System

This project is a Streamlit-based web application that recommends jobs to users based on their resume. It uses **BERT embeddings** and **Word2Vec embeddings**, combined into a hybrid model, to match resumes against job descriptions.

---

##  Features
- Upload a resume in **PDF** or **TXT** format.
- Extract text from resumes using `pdfplumber`.
- Generate embeddings with:
  - **BERT** (`bert-base-uncased` from Hugging Face Transformers)
  - **Word2Vec** (trained on job descriptions)
- Combine embeddings into a hybrid vector.
- Compute similarity between resume and job descriptions.
- Display top job recommendations with details like location, skills, education, and experience.

---

##  Project Structure
job-recommender/
│
├── app.py                  # Streamlit app entry point
├── recommender.py          # Job recommendation logic
├── model/
│   ├── bert_embeddings.py  # BERT embedding functions
│   ├── word2vec_embeddings.py # Word2Vec training + embeddings
│   ├── hybrid_model.py     # Hybrid embedding combination
│
├── utils/
│   └── preprocessing.py    # Text cleaning utilities
│
├── data/
│   └── jobs.csv            # Dataset of job postings
│
└── requirements.txt        # Dependencies

Running the App:
streamlit run app.py


   
