
# Import necessary libraries
import os

from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Import RAG utility functions
from rag_utils import retrieve, rag


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"
VECTORSTORE_PATH = "faiss_index"


# ---------------------------------------------------------
# Initialize the Flask application
# ---------------------------------------------------------

rag_api = Flask("Aurora Stay API")


# ---------------------------------------------------------
# Load the embedding model
# ---------------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ---------------------------------------------------------
# Load the saved FAISS vector store
# ---------------------------------------------------------

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


# ---------------------------------------------------------
# Default route
# ---------------------------------------------------------

@rag_api.get("/")
def home():
    """
    Handles GET requests to the root URL.
    """
    return "Welcome to the Aurora Stay RAG API!"


# ---------------------------------------------------------
# Relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    """
    Handles POST requests to /v1/relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3
    }

    Returns the top-k relevant chunks retrieved from
    the vector store.
    """

    # Get JSON data from request body
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "A JSON body with a 'query' field is required."}), 400

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)

    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query must be a non-empty string."}), 400
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        return jsonify({"error": "k must be an integer between 1 and 10."}), 400

    # Retrieve relevant chunks
    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    # Return the retrieved chunks
    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


# ---------------------------------------------------------
# Answer with relevant chunks endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    """
    Handles POST requests to /v1/answer_with_relevant_chunks.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns both the generated answer and the relevant
    chunks used to generate the answer.
    """

    # Get JSON data from request body
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "A JSON body with a 'query' field is required."}), 400

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query must be a non-empty string."}), 400
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        return jsonify({"error": "k must be an integer between 1 and 10."}), 400
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        return jsonify({"error": "temperature must be between 0 and 2."}), 400
    if not isinstance(top_p, (int, float)) or not 0 <= top_p <= 1:
        return jsonify({"error": "top_p must be between 0 and 1."}), 400
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 4096:
        return jsonify({"error": "max_tokens must be an integer between 1 and 4096."}), 400

    # Run the complete RAG pipeline
    answer, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    # Return answer, chunks, and parameters used
    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })


# ---------------------------------------------------------
# Answer endpoint
# ---------------------------------------------------------

@rag_api.post("/v1/answer")
def answer():
    """
    Handles POST requests to /v1/answer.

    Example request:
    {
        "query": "What is the cancellation policy?",
        "k": 3,
        "model_name": "gpt-4o-mini",
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 512
    }

    Returns only the generated answer.
    """

    # Get JSON data from request body
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"error": "A JSON body with a 'query' field is required."}), 400

    # Extract parameters
    query = data["query"]
    k = data.get("k", 2)
    model_name = data.get("model_name", "gpt-4o-mini")
    temperature = data.get("temperature", 0.0)
    top_p = data.get("top_p", 1.0)
    max_tokens = data.get("max_tokens", 512)

    if not isinstance(query, str) or not query.strip():
        return jsonify({"error": "query must be a non-empty string."}), 400
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
        return jsonify({"error": "k must be an integer between 1 and 10."}), 400
    if not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        return jsonify({"error": "temperature must be between 0 and 2."}), 400
    if not isinstance(top_p, (int, float)) or not 0 <= top_p <= 1:
        return jsonify({"error": "top_p must be between 0 and 1."}), 400
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= 4096:
        return jsonify({"error": "max_tokens must be an integer between 1 and 4096."}), 400

    # Run the complete RAG pipeline
    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    # Return only the answer
    return jsonify({
        "answer": generated_answer
    })


# ---------------------------------------------------------
# Run the Flask application
# ---------------------------------------------------------

if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=int(os.getenv("PORT", "7860")), debug=True)
