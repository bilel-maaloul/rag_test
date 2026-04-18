import numpy as np
from langchain.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

OPENAI_API_KEY = ""

# Load vector DB
embeddings = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

llm = ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini", temperature=0)

# Minimum cosine similarity (0-1) for a doc to be considered relevant.
# OpenAI embeddings tend to assign ~0.7 to loosely related text, so use a strict threshold.
SIMILARITY_THRESHOLD = 0.78


def _relevance_label(similarity: float) -> str:
    if similarity >= 0.85:
        return "Very Relevant"
    if similarity >= 0.78:
        return "Relevant"
    if similarity >= 0.70:
        return "Weakly Related"
    return "Not Relevant"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def ask_question(query):
    query_vec = np.array(embeddings.embed_query(query), dtype=np.float32)

    docs_with_scores = vectorstore.similarity_search_with_score(query, k=3)

    scored = []
    for doc, raw_distance in docs_with_scores:
        doc_vec = np.array(embeddings.embed_query(doc.page_content), dtype=np.float32)
        cosine = _cosine(query_vec, doc_vec)
        scored.append({
            "doc": doc,
            "raw_distance": float(raw_distance),
            "cosine": cosine,
            "percent": round(max(0.0, cosine) * 100, 1),
            "label": _relevance_label(cosine),
        })

    scored.sort(key=lambda x: x["cosine"], reverse=True)

    relevant = [s for s in scored if s["cosine"] >= SIMILARITY_THRESHOLD]

    def _serialize(items):
        return [
            {
                "content": s["doc"].page_content,
                "metadata": s["doc"].metadata,
                "similarity_score": s["raw_distance"],
                "cosine_similarity": round(s["cosine"], 4),
                "similarity_percent": s["percent"],
                "relevance": s["label"],
            }
            for s in items
        ]

    if not relevant:
        return {
            "response": "I don't have relevant information in my knowledge base to answer this question.",
            "is_relevant": False,
            "best_cosine": scored[0]["cosine"] if scored else None,
            "best_percent": scored[0]["percent"] if scored else None,
            "documents": _serialize(scored),
        }

    context = "\n".join([s["doc"].page_content for s in relevant])

    prompt = f"""
    Answer based ONLY on this context:
    {context}

    Question: {query}
    """

    response = llm.invoke(prompt).content

    return {
        "response": response,
        "is_relevant": True,
        "best_cosine": relevant[0]["cosine"],
        "best_percent": relevant[0]["percent"],
        "documents": _serialize(scored),
    }
