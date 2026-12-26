# Textbook Chatbot (RAG)

Ask questions about one textbook chapter. Every answer comes from the chapter and shows its pages. Questions the chapter does not cover are refused.

## Run

Python 3.11 or newer is needed. The first run downloads the packages and can take several minutes.

- Windows: `.\start_demo.bat`
- Mac or Linux: `./start_demo.sh`

Wait for `READY FOR THE DEMO`, then open http://localhost:8501.

## Add the language model

1. Create a free key at https://console.groq.com/keys
2. Copy `.env.example` to a new file named `.env`
3. Put the key after `GROQ_API_KEY=` and start the app again

A local Ollama model also works: set `OLLAMA_MODEL` in `.env`. With neither, the app quotes sentences from the chapter instead of writing an answer.

## Evaluate and test

Use `.venv\Scripts\python` on Windows and `.venv/bin/python` on Mac or Linux.

```
python scripts/evaluate.py            # 20 questions with the model in .env
python scripts/evaluate.py --no-llm   # the same questions without an LLM
python scripts/evaluate.py --rescore  # score the saved answers again
python -m unittest discover tests
```

## Files

| Path | Content |
| --- | --- |
| `app.py` | Streamlit interface |
| `rag/loader.py` | PDF reading, cleaning and chunking |
| `rag/index.py` | Embeddings and FAISS search |
| `rag/llm.py` | Choice of the language model |
| `rag/pipeline.py` | Prompt, guards against unsupported answers, citations |
| `rag/config.py` | All settings |
| `data/` | The chapter (PDF) |
| `evaluation/` | Questions and results |
| `models/` | The embedding model, included so no download is needed |
| `REPORT.md` | Short report |

## Chapter

Chapter 7, "Deep Learning and AI Basics", from *Principles of Data Science*, OpenStax, Rice University, CC BY-NC-SA 4.0 (https://openstax.org/details/books/principles-data-science). The PDF was typeset from the publisher's open source files, so its page numbers differ from the official edition. One unnumbered plot in section 7.2 is missing because its image is not in those files.
