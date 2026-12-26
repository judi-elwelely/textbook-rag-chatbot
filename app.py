"""Textbook chatbot: the Streamlit interface. Run with: streamlit run app.py"""
import hashlib
import html
import io
import json
import re

import streamlit as st

from rag import config
from rag.index import build_index
from rag.llm import get_provider
from rag.loader import PdfError
from rag.pipeline import ask

SAMPLE_QUESTIONS = [
    "What is backpropagation?",
    "What do pooling layers do in a CNN?",
    "Who introduced the perceptron and when?",
    "Who won the 2022 FIFA World Cup?",
]

st.set_page_config(page_title="Textbook Chatbot", page_icon="📖", layout="wide")
state = st.session_state
state.setdefault("index", None)
state.setdefault("file_id", None)
state.setdefault("messages", [])


@st.cache_resource(show_spinner=False)
def load_provider():
    return get_provider()


def open_chapter(data: bytes, name: str):
    """Read, split, embed and index a PDF, showing each step."""
    file_id = hashlib.sha256(data).hexdigest()
    if state.file_id == file_id:
        return
    state.update(index=None, messages=[], file_id=file_id)
    with st.spinner(f"Reading {name}, splitting it and building the FAISS index…"):
        try:
            state.index = build_index(io.BytesIO(data), name)
        except PdfError as error:
            state.file_id = None
            st.sidebar.error(str(error))


def conversation_text() -> str:
    lines = [f"# Conversation about {state.index.name}\n"]
    for message in state.messages:
        if message["role"] == "user":
            lines.append(f"**Question:** {message['text']}\n")
        else:
            answer = message["answer"]
            pages = ", ".join(f"[{s.number}] {s.pages}" for s in answer.sources if s.cited)
            lines.append(f"**Answer:** {answer.text}\n" + (f"\nReferences: {pages}\n" if pages else ""))
    return "\n".join(lines)


def readable(text: str) -> str:
    """Join lines that the PDF broke in the middle of a sentence. Short lines (lists, code) stay."""
    return re.sub(r"(?<=[^\n]{60})\n(?! )", " ", text)


def show_answer(answer):
    if answer.status == "refused":
        st.warning(answer.text, icon=":material/block:")
        st.caption(f"Best similarity {answer.best_score:.2f}. No supported answer was found, so none is shown.")
        return
    st.markdown(answer.text)
    if answer.note:
        st.info(answer.note)
    cited = [source for source in answer.sources if source.cited]
    pages = ", ".join(dict.fromkeys(source.pages for source in cited))
    with st.expander(f"Supporting references: {pages}", icon=":material/menu_book:"):
        for source in sorted(answer.sources, key=lambda s: (not s.cited, s.number)):
            label = "cited" if source.cited else "retrieved, not cited"
            section = f" · section {source.section}" if source.section else ""
            st.markdown(f"**[{source.number}] {source.pages.capitalize()}**{section}  \n"
                        f":gray[similarity {source.score:.2f} · {label}]")
            st.html('<blockquote style="margin:0 0 1rem;padding:.6rem .9rem;background:#eef4f4;'
                    'white-space:pre-line;font-size:.92rem">' + html.escape(readable(source.text)) + "</blockquote>")
    details = f"{answer.provider} · {answer.seconds:.1f} s"
    if answer.support is not None and "no LLM" not in answer.provider:
        details += f" · {answer.support:.0%} of the answer's words are in the passages"
    st.caption(details)
    if answer.search_question and answer.search_question != message_question(answer):
        st.caption(f"Searched for: {answer.search_question}")


def message_question(answer) -> str:
    for number, message in enumerate(state.messages):
        if message.get("answer") is answer:
            return state.messages[number - 1]["text"]
    return ""


provider = load_provider()

with st.sidebar:
    st.header("Chapter")
    upload = st.file_uploader("Upload a textbook chapter (PDF)", type="pdf")
    sample = st.button("Use the sample chapter", width="stretch", disabled=not config.SAMPLE_PDF.exists())

# A new upload is opened once; pressing the button afterwards switches to the sample.
if upload is not None and state.get("upload_id") != upload.file_id:
    state.upload_id = upload.file_id
    open_chapter(upload.getvalue(), upload.name)
elif sample:
    open_chapter(config.SAMPLE_PDF.read_bytes(), config.SAMPLE_PDF.name)

index = state.index
with st.sidebar:
    if index:
        st.success(f"Ready: {index.name}")
        first, second, third = st.columns(3)
        first.metric("Pages", index.pages)
        second.metric("Chunks", len(index.chunks))
        third.metric("Vector size", index.dimensions)
    st.header("Language model")
    if provider.is_llm:
        st.write(provider.label)
    else:
        st.warning("No LLM is set. Answers are quoted from the chapter. "
                   "Add GROQ_API_KEY to the .env file and restart.")
    if state.messages:
        st.header("Conversation")
        if st.button("Clear the conversation", width="stretch"):
            state.messages = []
            st.rerun()
        st.download_button("Download the conversation", conversation_text(),
                           "conversation.md", "text/markdown", width="stretch")

st.title("Textbook Chatbot")
if not index:
    st.write("Upload a textbook chapter in the sidebar, or press **Use the sample chapter**. "
             "Then ask questions about it. Every answer shows the pages it comes from.")
    st.stop()

chat, chunks_tab, evaluation = st.tabs(["Chat", "Chunks and vectors", "Evaluation"])

with chunks_tab:
    st.write(f"The chapter was split into **{len(index.chunks)}** chunks of at most {config.CHUNK_SIZE} "
             f"characters, with an overlap of up to {config.CHUNK_OVERLAP}. Each chunk is a vector of "
             f"{index.dimensions} numbers in a FAISS index.")
    number = st.number_input("Chunk", 1, len(index.chunks), min(13, len(index.chunks)))
    chunk = index.chunks[number - 1]
    following = index.chunks[number] if number < len(index.chunks) else None
    text = chunk.page_content
    shared = max(0, chunk.metadata["start"] + len(text) - following.metadata["start"]) if following else 0
    cut = len(text) - shared
    marked = html.escape(text[:cut]) + (f"<mark>{html.escape(text[cut:])}</mark>" if shared else "")
    left, right = st.columns(2)
    box = '<div style="white-space:pre-line;font-size:.92rem;padding:.8rem;background:#eef4f4">{}</div>'
    left.markdown(f"**Chunk {number}** · page {chunk.metadata['page']}")
    left.html(box.format(readable(marked)))
    if following:
        begin = html.escape(following.page_content[:shared])
        rest = html.escape(following.page_content[shared:])
        right.markdown(f"**Chunk {number + 1}** · page {following.metadata['page']}")
        right.html(box.format(readable((f"<mark>{begin}</mark>" if shared else "") + rest)))
    st.caption(f"Highlighted: the {shared} characters that both chunks share.")
    vector = index.store.index.reconstruct(int(number - 1))
    st.write("First 12 numbers of this chunk's vector:")
    st.code("  ".join(f"{value:+.3f}" for value in vector[:12]), language=None)

with evaluation:
    files = [config.ROOT / "evaluation" / name for name in ("results.json", "results_no_llm.json")]
    files = [file for file in files if file.exists()]
    if not files:
        st.write("No results yet. Run `python scripts/evaluate.py`.")
    for file in files:
        result = json.loads(file.read_text(encoding="utf-8"))
        st.subheader(result["model"])
        st.table({"Measure": list(result["summary"]), "Result": list(result["summary"].values())})
        with st.expander("All questions and answers"):
            st.dataframe(
                [{"#": r["id"], "Question": r["question"], "Result": "Pass" if r["correct"] else "Fail",
                  "Similarity": r["best_similarity"], "Answer": r["answer"]} for r in result["rows"]],
                hide_index=True, width="stretch")

with chat:
    for message in state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.write(message["text"])
            else:
                show_answer(message["answer"])
    picked = None
    if not state.messages and index.name == config.SAMPLE_PDF.name:
        st.write("Ask a question, or try one of these:")
        columns = st.columns(2)
        for number, question in enumerate(SAMPLE_QUESTIONS):
            if columns[number % 2].button(question, width="stretch"):
                picked = question

question = st.chat_input("Ask a question about the chapter") or picked
if question:
    history = [(state.messages[n - 1]["text"], message["answer"].text)
               for n, message in enumerate(state.messages)
               if message["role"] == "assistant" and message["answer"].status == "answered"]
    with chat, st.chat_message("user"):
        st.write(question)
    with chat, st.chat_message("assistant"), st.spinner("Searching the chapter…"):
        answer = ask(index, question, history, provider)
    state.messages += [{"role": "user", "text": question}, {"role": "assistant", "answer": answer}]
    st.rerun()
