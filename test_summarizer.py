"""Offline tests: DummyLM stands in for a real model, so no API key is needed."""

import dspy
import pytest
from dspy.utils import DummyLM

from summarizer import NotesSummarizer, split_notes


def test_short_notes_stay_one_chunk():
    assert split_notes("Mitochondria make ATP.") == ["Mitochondria make ATP."]


def test_empty_notes_give_no_chunks():
    assert split_notes("   \n\n ") == []


def test_long_notes_split_under_limit():
    notes = "\n\n".join(f"Paragraph {i}: " + "word " * 200 for i in range(30))
    chunks = split_notes(notes, max_chars=3000)
    assert len(chunks) > 1
    assert all(len(c) <= 3000 for c in chunks)
    # Nothing lost: every paragraph lands in some chunk.
    assert all(any(f"Paragraph {i}:" in c for c in chunks) for i in range(30))


def test_huge_single_line_is_hard_cut():
    chunks = split_notes("x" * 10_000, max_chars=3000)
    assert all(len(c) <= 3000 for c in chunks)
    assert sum(len(c) for c in chunks) == 10_000


def test_pipeline_end_to_end_with_dummy_model():
    lm = DummyLM(
        [
            {"plan": "...", "key_points": ["Glycolysis splits glucose", "Makes 2 ATP"]},
            {
                "plan": "...",
                "title": "Cell respiration",
                "top_points": ["Glycolysis splits glucose into pyruvate", "Net 2 ATP"],
                "condensed_notes": "## Glycolysis\n- Glucose -> 2 pyruvate\n- Net 2 ATP",
                "review_questions": ["What does glycolysis produce?"],
            },
        ]
    )
    with dspy.context(lm=lm):
        result = NotesSummarizer()(notes="Glycolysis happens in the cytoplasm...", course_context="BIOL")

    assert result.title == "Cell respiration"
    assert result.top_points[0].startswith("Glycolysis")
    assert result.chunks_used == 1
    assert "# Cell respiration" in result.to_markdown()


def test_empty_notes_raise():
    with pytest.raises(ValueError):
        NotesSummarizer()(notes="   ")
