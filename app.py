"""Streamlit front end for the AI notes summarizer.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import os

import dspy
import streamlit as st
from dotenv import load_dotenv

from summarizer import DETAIL_LEVELS, NotesSummarizer, build_lm, word_count

load_dotenv()

st.set_page_config(page_title="Notes Summarizer", page_icon="📝", layout="wide")


@st.cache_resource
def get_summarizer() -> NotesSummarizer:
    return NotesSummarizer()


# ---------- Sidebar: settings ----------
with st.sidebar:
    st.header("Settings")
    model = st.text_input(
        "Model",
        value=os.getenv("MODEL", "openai/gpt-4o-mini"),
        help="Any LiteLLM model string, e.g. openai/gpt-4o-mini or gemini/gemini-2.5-flash",
    )
    api_key = st.text_input(
        "API key (optional)",
        type="password",
        help="Leave blank to use OPENAI_API_KEY / GEMINI_API_KEY from your .env file.",
    )
    detail_level = st.radio("Summary length", list(DETAIL_LEVELS), index=1)
    st.caption(DETAIL_LEVELS[detail_level])

# ---------- Main page ----------
st.title("📝 Notes Summarizer")
st.write(
    "Paste your class notes and get back the points your professor is most likely to "
    "emphasize, plus a shorter, cleaned-up version of your notes."
)

course_context = st.text_input(
    "Course or topic (optional)",
    placeholder="e.g. BIOL 1010, cell respiration",
)
emphasis = st.text_area(
    "Anything the professor said would be important? (optional)",
    placeholder="e.g. 'Know the steps of glycolysis for the midterm'",
    height=80,
)

uploaded = st.file_uploader("Upload notes (.txt or .md)", type=["txt", "md"])
default_notes = uploaded.read().decode("utf-8", errors="ignore") if uploaded else ""
notes = st.text_area("Your notes", value=default_notes, height=320, placeholder="Paste your notes here...")

if notes:
    st.caption(f"{word_count(notes):,} words")

if st.button("Summarize", type="primary", disabled=not notes.strip()):
    context = " ".join(part for part in [course_context.strip(), emphasis.strip()] if part)
    try:
        lm = build_lm(model.strip(), api_key.strip() or None)
        with st.spinner("Reading your notes..."):
            with dspy.context(lm=lm):
                st.session_state.result = get_summarizer()(
                    notes=notes, course_context=context, detail_level=detail_level
                )
                st.session_state.original_words = word_count(notes)
    except ValueError as err:
        st.warning(str(err))
    except Exception as err:  # API key, model name, network, etc.
        st.error(f"Something went wrong talking to the model: {err}")

result = st.session_state.get("result")
if result:
    st.divider()
    st.subheader(result.title)

    before = st.session_state.get("original_words", 0)
    after = word_count(result.condensed_notes)
    cols = st.columns(3)
    cols[0].metric("Original", f"{before:,} words")
    cols[1].metric("Condensed", f"{after:,} words")
    if before:
        cols[2].metric("Shorter by", f"{max(0, round(100 * (1 - after / before)))}%")

    key_tab, notes_tab, questions_tab = st.tabs(["Key points", "Condensed notes", "Review questions"])
    with key_tab:
        for i, point in enumerate(result.top_points, 1):
            st.markdown(f"**{i}.** {point}")
    with notes_tab:
        st.markdown(result.condensed_notes)
    with questions_tab:
        for question in result.review_questions:
            st.markdown(f"- {question}")

    st.download_button(
        "Download summary (.md)",
        data=result.to_markdown(),
        file_name="notes-summary.md",
        mime="text/markdown",
    )
