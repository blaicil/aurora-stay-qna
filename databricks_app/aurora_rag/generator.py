"""Answer generation through a Databricks Model Serving chat endpoint."""

from __future__ import annotations

from dataclasses import dataclass

from databricks.sdk import WorkspaceClient

NOT_ENOUGH_INFO = (
    "The available policy documents do not contain enough information to answer this "
    "question. Please check with the front desk manager."
)

# Rules carried over unchanged from the original backend/rag_utils.py prompt.
PROMPT_TEMPLATE = """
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
   "{not_enough_info}"
   If only part of the question can be answered, answer that part and state which part could not be answered.
10. Keep the answer concise, factual, and easy for hotel staff to relay to a guest. Use short bullet points when listing several items.

Answer:
"""


def build_prompt(query: str, retrieved_chunks: list[str]) -> str:
    return PROMPT_TEMPLATE.format(
        query=query,
        retrieved_chunks=retrieved_chunks,
        not_enough_info=NOT_ENOUGH_INFO,
    )


@dataclass
class Generation:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class ServingEndpointGenerator:
    def __init__(self, client: WorkspaceClient, endpoint: str):
        self.endpoint = endpoint
        # OpenAI-compatible client pointed at <workspace>/serving-endpoints, authenticated
        # with the same credentials as the WorkspaceClient (the app's service principal).
        self._openai = client.serving_endpoints.get_open_ai_client()

    def generate(
        self,
        prompt: str,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 512,
    ) -> Generation:
        response = self._openai.chat.completions.create(
            model=self.endpoint,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        usage = getattr(response, "usage", None)
        return Generation(
            text=response.choices[0].message.content or "",
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )
