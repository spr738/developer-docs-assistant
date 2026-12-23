# Developer Documentation Assistant

A local documentation search and question-answering service with BM25, vector ranking, reciprocal rank fusion, source citations, streaming responses and retrieval evaluation.

## Run offline

Python 3.10+ is sufficient for the default mode.

```bash
python assistant.py "How do I retry a failed job?"
python -m unittest discover -v
python evaluate.py
python assistant.py --serve
```

POST `{"question":"How does inventory expire?"}` to `http://localhost:8082/query`. POST to `/stream` for server-sent events. The default answer consists of retrieved excerpts with source paths.

## Index technical documentation

```bash
python assistant.py --docs path/to/markdown "How does the scheduler retry?"
```

The included Markdown files describe the accompanying portfolio projects. The default vector representation uses hashed token counts. For sentence embeddings, install the optional dependency and add `--semantic`.

```bash
pip install -r requirements-semantic.txt
python assistant.py --semantic "How do retries work?"
```

The embedding model downloads on first use. Semantic mode also enables similarity-based cache reuse at a high threshold. Cache reuse can still return an unsuitable answer for a subtly different question.

## Optional shared cache

Install `requirements-redis.txt` and set `REDIS_URL` to a local Redis instance. Without it, the bounded cache lives in the process. Cache names include the document fingerprint and retrieval mode.

## Optional generated answers

Set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY` for an OpenAI-compatible provider, then run `python assistant.py --serve --llm`. The service sends retrieved excerpts and the question to that provider. Use documents appropriate for that destination. The streaming endpoint forwards generated text chunks and returns source paths.

## Evaluation

`evaluate.py` reports recall at three and mean reciprocal rank on four labelled example questions. This small fixture is a smoke test. Add representative questions and human-reviewed citation and answer labels before drawing conclusions about answer faithfulness.

## Container

```bash
docker build -t developer-docs-assistant .
docker run --rm -p 8082:8082 developer-docs-assistant
```
