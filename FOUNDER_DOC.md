# Notes Summarizer: Founder Brief

## The problem

Students take long notes because they can't tell, in the moment, what the professor will actually emphasize. Everything feels important, so everything gets written down. The result:

- **Notes are too long to study from.** Ten pages of lecture notes hide the three ideas that matter.
- **Review time is spent re-reading, not learning.** Students skim the same material over and over without knowing what to focus on.
- **Cutting notes down is hard work.** Condensing well means deciding what matters, and that is the exact skill the student is unsure about.

**Who it's for:** high school and college students, especially in content-heavy courses (biology, history, economics, intro CS) where lectures cover far more than the exam tests.

## The solution

A simple web app: paste your notes in, and get back

1. **Key points:** the ideas a professor is most likely to emphasize, ranked.
2. **Condensed notes:** a shorter, cleaned-up version of the notes with headings and bullets (about 15–40% of the original, depending on the chosen length).
3. **Review questions:** a few questions to test whether you actually understand the material.

Students can optionally add the course name or anything the professor said would be important ("know glycolysis for the midterm"). The AI uses that to decide what to put first.

### Product principles

- **Only the student's material.** The AI is told never to add outside facts, so the summary can't introduce errors the student didn't write.
- **Keep the student's words.** Terminology from the notes is preserved so the summary matches the lecture.
- **Zero setup.** No account and no formatting rules: paste and click.

## How it works

```
Notes ──► Split into sections ──► Extract key points (per section) ──► Merge & rank ──► Summary
                                        ▲                                    ▲
                                  course / emphasis hints ───────────────────┘
```

1. **Split.** Long notes are broken at paragraph boundaries into sections of about 1,500 words, so no notes are too long to process.
2. **Extract.** For each section, the model pulls out the definitions, main ideas, formulas and anything the student marked as important, and skips filler and logistics.
3. **Merge and rank.** All key points are combined, duplicates removed, and ranked by likely emphasis. The model then writes the condensed notes and review questions at the length the student chose.

Short notes go through the same steps with a single section.

## Technical stack

| Layer | Choice | Why |
|---|---|---|
| Interface | **Streamlit** | A full web UI in one Python file; fast to iterate for an MVP. |
| AI pipeline | **DSPy** | Each step is a typed "signature" (inputs → outputs) instead of a hand-tuned prompt, so outputs come back as structured lists and text. The pipeline can later be optimized automatically with DSPy's optimizers once we have example data. |
| Model | **Any LLM via LiteLLM** (default: `openai/gpt-4o-mini`) | Swap providers (OpenAI, Gemini, etc.) by changing one setting; pick for cost and speed. |
| Config | `.env` file | API keys stay out of the code. |
| Testing | **pytest** + DSPy `DummyLM` | Pipeline logic is tested offline without spending API credits. |

### Code map

- `app.py`: the Streamlit page (inputs, results tabs, Markdown download)
- `summarizer.py`: the DSPy pipeline (splitting, the two signatures, the module)
- `tests/test_summarizer.py`: offline tests

## MVP scope

**In:** paste or upload `.txt`/`.md` notes, optional course and emphasis hints, three length options, key points, condensed notes, review questions, word-count reduction, Markdown download.

**Out, for now:** accounts and saved history, PDF/Word/handwritten notes, syllabus or slide uploads, flashcard export, mobile app.

## Risks and how we handle them

- **The AI guesses wrong about emphasis.** Mitigation: course and emphasis hints, and keeping the full condensed notes alongside the ranked points so nothing important is silently dropped.
- **Made-up facts.** Mitigation: instructions to use only the student's notes, plus low model temperature. Next step: a check that flags points not found in the original.
- **Cost per summary.** Small, fast models keep costs to fractions of a cent for typical notes. Long notes cost more because each section is one call.
- **Privacy.** Notes are sent to the model provider and are not stored by the app.

## What to measure

- Percent shorter (shown in the app) versus whether students say nothing important was lost
- Repeat use per student per week
- Thumbs up/down on each summary (next feature) to build a dataset for DSPy optimization

## Next steps

1. Add a thumbs up/down rating and collect examples of good summaries.
2. Use those examples with a DSPy optimizer to improve ranking quality.
3. Accept PDFs, slides and a syllabus, so emphasis can be matched against what the course actually lists.
4. Export to flashcards (Anki/Quizlet).
