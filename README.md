# Notes Summarizer

Paste your class notes and get back the key points your professor is most likely to emphasize, a shorter revised version, and review questions. Built with DSPy and Streamlit.

See **FOUNDER_DOC.md** for the problem, solution approach and technical stack.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your API key
streamlit run app.py
```

The app opens at http://localhost:8501.

## Choosing a model

Set `MODEL` in `.env` (or change it in the sidebar) to any LiteLLM model string:

- OpenAI: `openai/gpt-4o-mini` with `OPENAI_API_KEY`
- Gemini: `gemini/gemini-2.5-flash` with `GEMINI_API_KEY`

You can also paste a key into the sidebar instead of using `.env`.

## Tests

```bash
pytest
```

The tests use DSPy's `DummyLM`, so they run without an API key.
