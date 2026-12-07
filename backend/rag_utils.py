
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the information in the Retrieved Policy Information. Do not use outside knowledge or general hotel industry practice.
    2. Do not assume, guess, or invent fees, times, deadlines, amenities, or property details that are not explicitly stated.
    3. Answer the guest's specific question directly in the first sentence, then add supporting details.
    4. Include every relevant amount, time, deadline, property code, and rate-plan condition needed to fully answer the question.
    5. Always mention relevant conditions, exceptions, and limitations (e.g. Advance Purchase vs. flexible rates, service animals vs. pets, property-specific rules).
    6. If the question covers multiple parts or multiple properties, answer each part / property separately and clearly.
    7. Do not include retrieved information that is unrelated to the question.
    8. If the retrieved information conflicts, state the conflict clearly instead of choosing one version.
    9. If the retrieved information is insufficient to answer the question, say exactly:
       "The available policy documents do not contain enough information to answer this question. Please check with the front desk manager."
       If only part of the question can be answered, answer that part and state which part could not be answered.
    10. Keep the answer concise, factual, and easy for hotel staff to relay to a guest. Use short bullet points when listing several items.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
