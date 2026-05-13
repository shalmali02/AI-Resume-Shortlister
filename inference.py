# inference.py
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# Load model once
model = SentenceTransformer('all-mpnet-base-v2')

def embed_texts(texts):
    # texts: list of strings
    return model.encode(texts, show_progress_bar=False)

def rank_resumes(job_desc, resumes_df, topk=10):
    # resumes_df must have column 'resume_text'
    job_emb = embed_texts([job_desc])
    resume_embs = embed_texts(resumes_df['resume_text'].tolist())
    sims = cosine_similarity(job_emb, resume_embs)[0]
    out = resumes_df.copy()
    out['score'] = sims
    return out.sort_values('score', ascending=False).head(topk)

if __name__ == '__main__':
    df = pd.read_csv('synthetic_resumes.csv')
    top = rank_resumes(df.loc[0,'job_desc'], df, topk=5)
    print(top[['resume_text','score','label']])
