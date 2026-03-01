# rag_recommendation.py


import os
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# Load .env
load_dotenv()

# Groq client
print("GROQ_API_KEY starts with:", (os.getenv("GROQ_API_KEY") or "None")[:6])

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---- Local Embedding Model 
EMBED_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def get_embedding(text: str) -> np.ndarray:
    """Return a vector embedding using local model."""
    emb = EMBED_MODEL.encode(text)
    return np.array(emb, dtype="float32")


def cosine_sim(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ------------------ Knowledge Base ------------------
KNOWLEDGE_CHUNKS = [
    {
        "id": "folliculitis_overview",
        "text": (
            "Folliculitis is an inflammation of the hair follicles. It appears as red or pus-filled bumps, "
            "sometimes itchy or tender. Mild cases can improve with gentle cleansing and avoiding heavy oils."
        )
    },
    {
        "id": "scalp_hygiene",
        "text": (
            "Good scalp hygiene helps reduce irritation. Use mild, fragrance-free shampoo, avoid harsh products, "
            "and avoid scratching or picking at bumps. Clean pillowcases and avoid sharing combs or hats."
        )
    },
    {
        "id": "itching",
        "text": (
            "If itching is present, avoid scratching as it worsens inflammation. Cool compresses may help reduce discomfort. "
            "Persistent itching should be evaluated by a dermatologist."
        )
    },
    {
        "id": "pain_and_tenderness",
        "text": (
            "Painful bumps may indicate deeper inflammation. Avoid tight hairstyles, helmets, or pressure on the scalp. "
            "Warm (not hot) compresses may soothe the area."
        )
    },
    {
        "id": "pus_and_spreading",
        "text": (
            "Pus, spreading redness, or rapidly growing bumps suggest a stronger infection. Do NOT squeeze bumps. "
            "Medical attention may be needed if symptoms worsen."
        )
    },
    {
        "id": "duration_chronic",
        "text": (
            "Symptoms lasting several weeks or recurring frequently may indicate chronic folliculitis. "
            "A dermatologist should evaluate underlying causes."
        )
    },
    {
        "id": "red_flags",
        "text": (
            "Red flags include fever, large areas of redness, rapid spreading, severe pain, or feeling unwell. "
            "Seek urgent medical care if these appear."
        )
    },
    {
        "id": "general_reassurance",
        "text": (
            "AI tools provide guidance but do not replace real medical advice. If symptoms persist or worsen, "
            "consult a dermatologist for proper diagnosis."
        )
    }
]

# Precompute embeddings
KB = []
for item in KNOWLEDGE_CHUNKS:
    KB.append({
        "id": item["id"],
        "text": item["text"],
        "embedding": get_embedding(item["text"])
    })


def retrieve_relevant_chunks(query: str, k=3):
    """Retrieve the most relevant knowledge chunks via cosine similarity."""
    q_emb = get_embedding(query)
    scores = []
    for item in KB:
        sim = cosine_sim(q_emb, item["embedding"])
        scores.append((sim, item))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scores[:k]]


# ------------------ Groq LLM Recommendation ------------------
def generate_recommendation(diagnosis: str, description: str) -> str:
    diagnosis = diagnosis or "unknown"
    description = description or "No symptoms provided."

    query = f"Diagnosis: {diagnosis}\nSymptoms: {description}"
    retrieved = retrieve_relevant_chunks(query, k=3)

    context = "\n".join([f"- {c['text']}" for c in retrieved])

    prompt = f"""
You are an AI dermatology assistant.

Use ONLY the context below:

{context}

User:
Diagnosis: {diagnosis}
Symptoms: {description}

Write a short, helpful recommendation (2–4 paragraphs):
- Use simple, reassuring language.
- Suggest gentle self-care steps.
- Do NOT prescribe medicines or name drugs.
- Do NOT give treatment protocols.
- Tell them when to see a dermatologist.
"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",   
        messages=[
            {"role": "system", "content": "You provide safe general scalp advice."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.4,
        max_tokens=350,
    )

    # Groq client returns an object where `message.content` is the text
    return response.choices[0].message.content

