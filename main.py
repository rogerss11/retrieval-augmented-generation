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

# Load transformer model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Load LLM
CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")
if not CAMPUSAI_API_KEY:
    from dotenv import load_dotenv
    load_dotenv(os.path.expanduser("~/.env"))
    CAMPUSAI_API_KEY = os.getenv("CAMPUSAI_API_KEY")


model = "openai/" + os.getenv("CAMPUSAI_MODEL")
api_url = os.getenv("CAMPUSAI_API_URL")

lm = dspy.LM(api_key=CAMPUSAI_API_KEY, api_base=api_url, model=model)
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
    courses[course_code]["embedded_course"] = model.encode(
        json.dumps(courses[course_code]), convert_to_tensor=True
    )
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
    query_embedding = model.encode(query.lower(), convert_to_tensor=True)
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
    course_texts = [json.dumps(courses[course]) for course in courses]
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
    mode: str = Query("dense", regex="^(dense|sparse|hybrid)$"),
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
    mode: str = Query("dense", regex="^(dense|sparse|hybrid)$"),
):
    PROMPT_TEMPLATE = ""
    lm_response = lm.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert educational advisor. "
                    "Based on the provided course information, "
                    "answer the user's query concisely and accurately."
                ),
            },
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(query=query),
            },
        ],
        max_tokens=300,
        temperature=0.2,
    )
    results = lm_response.choices[0].message["content"]

    return {
        "query": query,
        "mode": mode,
        "results": results,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
