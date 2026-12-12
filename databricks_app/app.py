"""Aurora Stays policy assistant: Streamlit UI running as a Databricks App."""

import uuid

import streamlit as st

from aurora_rag import build_rag, get_settings

st.set_page_config(page_title="Aurora Stays", page_icon="🏨", layout="wide")


# ---------------------------------------------------------
# One pipeline per app process (clients, thread pool, MLflow setup)
# ---------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_rag():
    return build_rag(get_settings())


def current_user_email() -> str | None:
    # Databricks Apps forward the signed-in user's identity in request headers.
    try:
        headers = st.context.headers
        return headers.get("X-Forwarded-Email") or headers.get("X-Forwarded-Preferred-Username")
    except Exception:
        return None


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "turns" not in st.session_state:
    st.session_state.turns = []  # list of dicts: query, answer, chunks, log_id, trace_id

settings = get_settings()
user_email = current_user_email()


# ---------------------------------------------------------
# Sidebar - model parameters
# ---------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, 2,
                  help="Number of relevant chunks fetched from Vector Search.")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1,
                            help="Higher values make the output more creative; lower values more focused.")
    max_tokens = st.slider("Max tokens", 64, 2048, 512, 64,
                           help="Maximum number of tokens in the generated answer.")
    show_chunks = st.toggle("Show relevant chunks", value=False)

    st.divider()
    st.caption(f"LLM endpoint: `{settings.llm_endpoint}`")
    st.caption(f"Vector index: `{settings.vs_index_name}`")
    if st.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.turns = []
        st.rerun()


# ---------------------------------------------------------
# Main area
# ---------------------------------------------------------

st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies.")


def on_feedback(idx: int):
    turn = st.session_state.turns[idx]
    rating = st.session_state.get(f"fb_{turn['log_id']}")
    if rating is None:
        return
    get_rag().record_feedback(
        log_id=turn["log_id"],
        session_id=st.session_state.session_id,
        user_email=user_email,
        rating=int(rating),  # 1 = thumbs up, 0 = thumbs down
        trace_id=turn.get("trace_id"),
    )


def render_turn(idx: int, turn: dict):
    with st.chat_message("user"):
        st.write(turn["query"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if show_chunks and turn["chunks"]:
            with st.expander("Relevant chunks"):
                for i, c in enumerate(turn["chunks"], start=1):
                    score = f" · score {c.score:.3f}" if c.score is not None else ""
                    st.markdown(f"**Chunk {i}** · `{c.source}`{score}")
                    st.write(c.content)
        st.feedback("thumbs", key=f"fb_{turn['log_id']}", on_change=on_feedback, args=(idx,))


for i, turn in enumerate(st.session_state.turns):
    render_turn(i, turn)

query = st.chat_input("e.g., What is the pet fee at ASH-MIA Brickell?")

if query:
    try:
        with st.spinner("Thinking…"):
            result = get_rag().answer(
                query,
                k=k,
                temperature=temperature,
                max_tokens=max_tokens,
                session_id=st.session_state.session_id,
                user_email=user_email,
            )
    except Exception as exc:
        with st.chat_message("user"):
            st.write(query)
        st.error(f"Sorry, the assistant could not answer right now. ({type(exc).__name__})")
    else:
        turn = {
            "query": query,
            "answer": result.answer,
            "chunks": result.chunks,
            "log_id": result.log_id,
            "trace_id": result.trace_id,
        }
        st.session_state.turns.append(turn)
        render_turn(len(st.session_state.turns) - 1, turn)
