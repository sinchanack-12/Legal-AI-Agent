"""
Legal AI Agent — Streamlit chat UI.

Run with:
    streamlit run app.py

Requires:
  - COHERE_API_KEY set in a .env file (see .env.example)
  - An index already built via `python ingest.py` (documents in ./data)
"""
import os
import streamlit as st
from audio_recorder_streamlit import audio_recorder

from rag_engine import LegalRAGEngine
from voice_input import transcribe_audio_bytes
from ingest import build_index
from config import DATA_DIR

st.set_page_config(page_title="Legal AI Research Assistant", page_icon="⚖️", layout="wide")

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"/"assistant", "content": str, "sources": [...]}
if "cohere_history" not in st.session_state:
    st.session_state.cohere_history = []  # Cohere-formatted chat_history for follow-up context
if "engine" not in st.session_state:
    try:
        st.session_state.engine = LegalRAGEngine()
        st.session_state.engine_error = None
    except FileNotFoundError as e:
        st.session_state.engine = None
        st.session_state.engine_error = str(e)

# ---------- Sidebar ----------
with st.sidebar:
    st.title("⚖️ Legal AI Agent")
    st.caption("Internal case-law & judgment research assistant")
    st.markdown("---")
    st.markdown(
        "**How it works**\n"
        "1. Documents in `./data` are chunked & embedded (Cohere)\n"
        "2. Your question is matched against them (FAISS + Cohere Rerank)\n"
        "3. Cohere Chat answers, grounded in only those passages\n"
    )
    st.markdown("---")
    if st.session_state.engine is None:
        st.error("No document index found.")
        st.caption("Upload documents below, or drop files into `data/` and run `python ingest.py`.")
    else:
        st.success(f"Index loaded — {len(st.session_state.engine.metadata)} chunks available.")
    st.markdown("---")

    # ---------- Multi-file upload + rebuild ----------
    st.subheader("📁 Add documents")
    uploaded_files = st.file_uploader(
        "Upload case files, judgments, or statutes",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="You can select or drag multiple files at once.",
    )
    add_reset = st.checkbox(
        "Replace existing index (rebuild from scratch)", value=False,
        help="Off = keep previously indexed docs and only add these. On = wipe and reindex everything currently in data/.",
    )
    if st.button("⚙️ Add & build index", disabled=not uploaded_files):
        os.makedirs(DATA_DIR, exist_ok=True)
        for f in uploaded_files:
            with open(os.path.join(DATA_DIR, f.name), "wb") as out:
                out.write(f.getbuffer())
        with st.spinner(f"Indexing {len(uploaded_files)} document(s)... this can take a minute."):
            build_index(reset=add_reset)
        # reload the engine so the new index is picked up immediately
        try:
            st.session_state.engine = LegalRAGEngine()
            st.session_state.engine_error = None
            st.success("Index updated.")
        except FileNotFoundError as e:
            st.session_state.engine = None
            st.session_state.engine_error = str(e)
        st.rerun()
    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.session_state.cohere_history = []
        st.rerun()
    st.caption("⚠️ Research aid only — always verify against primary sources before advising or filing.")

st.header("Ask about cases, statutes, or judgments")

# ---------- Render chat history ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- {s}")

# ---------- Input row: text + voice ----------
col1, col2 = st.columns([6, 1])
with col1:
    text_query = st.chat_input("Ask a legal research question...")
with col2:
    st.markdown("<div style='padding-top:6px;'></div>", unsafe_allow_html=True)
    audio_bytes = audio_recorder(
        text="",
        icon_size="2x",
        recording_color="#e63946",
        neutral_color="#457b9d",
    )

voice_query = None
if audio_bytes:
    with st.spinner("Transcribing..."):
        transcript = transcribe_audio_bytes(audio_bytes, source_format="wav")
    if transcript.startswith("__ERROR__"):
        st.warning(f"Voice transcription failed: {transcript}")
    elif transcript:
        voice_query = transcript
        st.info(f"🎤 Heard: \"{transcript}\"")
    else:
        st.warning("Couldn't make out any speech — try again, speaking clearly.")

query = text_query or voice_query

# ---------- Handle a new query ----------
if query:
    if st.session_state.engine is None:
        st.error("Can't answer yet — build the document index first (see sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Researching..."):
                result = st.session_state.engine.answer(query, st.session_state.cohere_history)
            st.markdown(result["text"])
            if result["sources"]:
                with st.expander("📚 Sources"):
                    for s in result["sources"]:
                        st.markdown(f"- {s}")

        st.session_state.messages.append({
            "role": "assistant", "content": result["text"], "sources": result["sources"],
        })
        # keep Cohere's own history format for coherent follow-up questions
        st.session_state.cohere_history.append({"role": "USER", "message": query})
        st.session_state.cohere_history.append({"role": "CHATBOT", "message": result["text"]})
