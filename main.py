from fastapi import FastAPI, Query
from pydantic import BaseModel
import jsonlines
import json
import sys
import os
import dspy
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import torch

# ---------------------- INITIALIZATION ----------------------
# Initialize FastAPI app
app = FastAPI()

# Load transformer model (keep separate from any LLM model variable)
sentence_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Load LLM (don't overwrite `sentence_model`)
dspy_api_key = os.getenv("CAMPUSAI_API_KEY")
if not dspy_api_key:
    from dotenv import load_dotenv
    load_dotenv(os.path.expanduser("~/.env"))
    dspy_api_key = os.getenv("CAMPUSAI_API_KEY")

campusai_model_name = os.getenv("CAMPUSAI_MODEL")
if not campusai_model_name:
    campusai_model_name = "gpt-3.5-turbo"
llm_model = "openai/" + campusai_model_name
api_url = os.getenv("CAMPUSAI_API_URL")

lm = dspy.LM(api_key=dspy_api_key, api_base=api_url, model=llm_model)
dspy.configure(lm=lm)
# ---------------------- DATA LOADING AND EMBEDDING ----------------------
# Load courses
with jsonlines.open("dtu_courses.jsonl", "r") as f:
    courses = {course["course_code"]: course for course in f}

print("Loaded dtu_courses.jsonl with", len(courses), "courses. Starting embedding...")

# Precompute embeddings with a CLI progress bar
total = len(courses)
bar_length = 40
for idx, course_code in enumerate(courses, start=1):
    # sentence_transformers.encode may return a numpy array; convert to torch tensor here
    emb = sentence_model.encode(json.dumps(courses[course_code]))
    courses[course_code]["embedded_course"] = torch.tensor(emb, dtype=torch.float)
    # simple CLI progress bar
    progress = idx / total
    filled = int(bar_length * progress)
    bar = "#" * filled + "-" * (bar_length - filled)
    print(f"\rEmbedding courses: |{bar}| {idx}/{total} ({progress*100:.1f}%)", end="", flush=True)

print("\nCourses and objectives have been embedded.")

# Helper function to search courses
def course_search(query: str, top_k: int, mode: str, alpha=0.5):
    if mode == "dense":
        alpha = 1.0
    elif mode == "sparse":
        alpha = 0.0
    
    # Compute dense similarities
    # encode query with the sentence transformer and convert to torch tensor
    q_emb = sentence_model.encode(query.lower())
    query_embedding = torch.tensor(q_emb, dtype=torch.float)
    similarities_dense = {}

    for course in courses:
        similarity = torch.nn.functional.cosine_similarity(
            query_embedding,
            courses[course]["embedded_course"],
            dim=0
        ).item()
        similarities_dense[course] = similarity

    sorted_similarities = sorted(similarities_dense.items(), key=lambda x: x[1], reverse=True)
    results = [
        {"course_code": c, "title": courses[c]["title"], "score": s}
        for c, s in sorted_similarities[:top_k]
    ]
    # Compute sparse similarities
    vectorizer = TfidfVectorizer()
    # Exclude non-serializable fields (like tensors) when creating texts for TF-IDF.
    course_texts = []
    for course in courses:
        # make a shallow copy without the embedding tensor
        course_data = {k: v for k, v in courses[course].items() if k != "embedded_course"}
        course_texts.append(json.dumps(course_data))
    tfidf_matrix = vectorizer.fit_transform(course_texts)
    query_tfidf = vectorizer.transform([query.lower()])
    similarities_sparse = (tfidf_matrix @ query_tfidf.T).toarray().flatten()
    course_codes = list(courses.keys())
    sparse_dict = {course_codes[i]: similarities_sparse[i] for i in range(len(course_codes))}
    # Combine similarities
    combined_similarities = {}
    for course in courses:
        combined_similarities[course] = (
            alpha * similarities_dense[course] + (1 - alpha) * sparse_dict[course]
        )
    sorted_combined = sorted(combined_similarities.items(), key=lambda x: x[1], reverse=True)
    results = [
        {"course_code": c, "title": courses[c]["title"], "score": s}
        for c, s in sorted_combined[:top_k]
    ]
    return {
        "query": query,
        "mode": mode,
        "results": results,
    }

# ---------------------- ROUTES ----------------------

@app.get("/v1/search")
def search_courses(
    query: str = Query(...),
    top_k: int = Query(10),
    mode: str = Query("hybrid", regex="^(dense|sparse|hybrid)$"),
):
    """
    Search for courses based on a free text query.
    Compare query embedding with titles and descriptions.
    Return top_k most similar courses.
    """
    return course_search(query, top_k, mode)

@app.get("/v1/ask")
def search_courses(
    query: str = Query(...),
    top_k: int = Query(10),
    mode: str = Query("hybrid", regex="^(dense|sparse|hybrid)$"),
):

    courses_found = course_search(query, top_k, mode)["results"]

    PROMPT = f"""You are a helpful assistant for DTU courses.
                Use the context below to answer the user's question.
                If the answer is not present, say you don't know.
                Question: {query}

                Context:
                {json.dumps(courses_found, indent=2)}

                Answer:"""
    
    lm_response = lm(messages=[
        {"role": "user", "content": PROMPT},
    ])
    results = lm_response.choices[0].message["content"]

    return {
        "query": query,
        "mode": mode,
        "results": results,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
