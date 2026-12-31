"""DSPy pipeline that turns long class notes into a short, exam-focused summary.

Flow:
  1. Split long notes into chunks that fit comfortably in one model call.
  2. Pull the key points out of each chunk (ExtractKeyPoints).
  3. Merge every chunk's key points into one ranked summary (WriteSummary).

Short notes skip straight to one chunk, so the pipeline is the same either way.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import dspy

# Roughly 1,500 words per chunk. Big enough to keep context, small enough to
# stay well under any modern model's input limit.
MAX_CHUNK_CHARS = 8000

DETAIL_LEVELS = {
    "Brief": "5 or fewer key points and a condensed version about 15% of the original length",
    "Standard": "5 to 8 key points and a condensed version about 25% of the original length",
    "Detailed": "8 to 12 key points and a condensed version about 40% of the original length",
}


class ExtractKeyPoints(dspy.Signature):
    """Read one section of a student's class notes and pull out what a professor
    is most likely to emphasize: core definitions, main ideas, formulas, cause and
    effect, and anything the notes mark as important (e.g. "on the exam", stars,
    repeated points). Skip filler, side stories, and logistics. Never invent facts
    that are not in the notes."""

    notes_section: str = dspy.InputField(desc="One section of the student's raw notes")
    course_context: str = dspy.InputField(
        desc="Course, topic, or what the professor said matters. May be empty."
    )
    key_points: list[str] = dspy.OutputField(
        desc="Short, self-contained key points from this section, most important first"
    )


class WriteSummary(dspy.Signature):
    """Combine key points from a student's notes into a study-ready summary.
    Remove duplicates, rank by how likely the professor is to emphasize each point,
    and keep the student's own terminology. Use only information from the key
    points; never add outside facts."""

    key_points: list[str] = dspy.InputField(desc="Key points gathered from every section of the notes")
    course_context: str = dspy.InputField(
        desc="Course, topic, or what the professor said matters. May be empty."
    )
    detail_level: str = dspy.InputField(desc="How long the summary should be")
    title: str = dspy.OutputField(desc="A short title for these notes")
    top_points: list[str] = dspy.OutputField(desc="The most important points, ranked, one sentence each")
    condensed_notes: str = dspy.OutputField(
        desc="A shorter, revised version of the notes in Markdown with headings and bullet points"
    )
    review_questions: list[str] = dspy.OutputField(
        desc="3 to 5 questions the student should be able to answer after studying"
    )


@dataclass
class NotesSummary:
    title: str
    top_points: list[str]
    condensed_notes: str
    review_questions: list[str]
    chunks_used: int = 1
    raw_key_points: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", "## Key points"]
        lines += [f"{i}. {p}" for i, p in enumerate(self.top_points, 1)]
        lines += ["", "## Condensed notes", "", self.condensed_notes.strip(), ""]
        if self.review_questions:
            lines += ["## Review questions"]
            lines += [f"- {q}" for q in self.review_questions]
        return "\n".join(lines) + "\n"


def split_notes(notes: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split notes on blank lines (then single lines) so chunks stay under max_chars
    without cutting a thought in half where possible."""
    notes = notes.strip()
    if len(notes) <= max_chars:
        return [notes] if notes else []

    chunks: list[str] = []
    current = ""
    for block in _blocks(notes, max_chars):
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block
    if current:
        chunks.append(current)
    return chunks


def _blocks(notes: str, max_chars: int) -> list[str]:
    """Paragraphs, with any paragraph that is still too long split by line, then hard-cut."""
    out: list[str] = []
    for para in (p.strip() for p in notes.split("\n\n")):
        if not para:
            continue
        if len(para) <= max_chars:
            out.append(para)
            continue
        for line in para.splitlines():
            while len(line) > max_chars:
                out.append(line[:max_chars])
                line = line[max_chars:]
            if line.strip():
                out.append(line)
    return out


class NotesSummarizer(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractKeyPoints)
        self.summarize = dspy.ChainOfThought(WriteSummary)

    def forward(self, notes: str, course_context: str = "", detail_level: str = "Standard") -> NotesSummary:
        chunks = split_notes(notes)
        if not chunks:
            raise ValueError("Paste some notes first.")

        key_points: list[str] = []
        for chunk in chunks:
            result = self.extract(notes_section=chunk, course_context=course_context)
            key_points.extend(p.strip() for p in result.key_points if p and p.strip())

        if not key_points:
            raise ValueError("Couldn't find any key points in these notes.")

        summary = self.summarize(
            key_points=key_points,
            course_context=course_context,
            detail_level=DETAIL_LEVELS.get(detail_level, DETAIL_LEVELS["Standard"]),
        )
        return NotesSummary(
            title=summary.title.strip() or "Notes summary",
            top_points=[p.strip() for p in summary.top_points if p and p.strip()],
            condensed_notes=summary.condensed_notes,
            review_questions=[q.strip() for q in summary.review_questions if q and q.strip()],
            chunks_used=len(chunks),
            raw_key_points=key_points,
        )


def build_lm(model: str, api_key: str | None = None) -> dspy.LM:
    """Create the language model. `model` is a LiteLLM model string such as
    'openai/gpt-4o-mini' or 'gemini/gemini-2.5-flash'. If api_key is empty,
    LiteLLM reads the provider's usual environment variable instead."""
    kwargs = {"temperature": 0.2, "max_tokens": 4000}
    if api_key:
        kwargs["api_key"] = api_key
    return dspy.LM(model, **kwargs)


def word_count(text: str) -> int:
    return len(text.split())
