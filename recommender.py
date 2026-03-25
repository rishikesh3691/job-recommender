from sklearn.metrics.pairwise import cosine_similarity

def recommend_jobs(user_embedding, job_embeddings, job_titles, top_n=5):
    similarities = cosine_similarity([user_embedding], job_embeddings)[0]
    ranked = sorted(list(zip(job_titles, similarities)), key=lambda x: x[1], reverse=True)
    return ranked[:top_n]
