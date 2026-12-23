import argparse
import collections
import hashlib
import json
import math
import os
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


def cosine(a, b):
    denom = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / denom if denom else 0.0


def hashed(text, size=384):
    v = [0.0] * size
    for word in tokens(text):
        pos = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % size
        v[pos] += 1
    return v


class Assistant:
    def __init__(self, folder="docs", semantic=False):
        self.encoder = None
        if semantic:
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunks = []
        for path in sorted(Path(folder).rglob("*.md")):
            words = path.read_text(encoding="utf-8").split()
            for i in range(0, len(words), 180):
                self.chunks.append((str(path.relative_to(folder)), " ".join(words[i:i+200])))
        if not self.chunks:
            raise ValueError("No markdown documents found")
        self.counts = [collections.Counter(tokens(t)) for _, t in self.chunks]
        self.df = collections.Counter(w for c in self.counts for w in c)
        self.avg = sum(sum(c.values()) for c in self.counts) / len(self.counts)
        self.vectors = [self.embed(t) for _, t in self.chunks]
        self.cache = {}
        self.fingerprint = hashlib.sha256(json.dumps(self.chunks).encode()).hexdigest()
        self.redis = None
        if os.getenv("REDIS_URL"):
            import redis
            self.redis = redis.Redis.from_url(os.environ["REDIS_URL"], decode_responses=True)
        self.cache_name = "docs-assistant:" + self.fingerprint + (":semantic" if semantic else ":hash")

    def cached_entries(self):
        if self.redis:
            return {q: json.loads(v) for q, v in self.redis.hgetall(self.cache_name).items()}
        return dict(self.cache)

    def remember(self, question, result):
        if self.redis:
            self.redis.hset(self.cache_name, question, json.dumps(result))
            self.redis.expire(self.cache_name, 3600)
            if self.redis.hlen(self.cache_name) > 256:
                self.redis.hdel(self.cache_name, next(iter(self.redis.hkeys(self.cache_name))))
        else:
            if len(self.cache) >= 256:
                self.cache.pop(next(iter(self.cache)), None)
            self.cache[question] = result

    def embed(self, text):
        return self.encoder.encode(text).tolist() if self.encoder else hashed(text)

    def bm25(self, query, index):
        c = self.counts[index]
        length = sum(c.values())
        n = len(self.counts)
        score = 0.0
        for word in set(tokens(query)):
            tf = c[word]
            if tf:
                idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / self.avg))
        return score

    def retrieve(self, query, k=3):
        vec = self.embed(query)
        lexical = sorted(range(len(self.chunks)), key=lambda i: self.bm25(query, i), reverse=True)
        dense = sorted(range(len(self.chunks)), key=lambda i: cosine(vec, self.vectors[i]), reverse=True)
        # Reciprocal rank fusion combines rankings without calibrating score scales.
        scores = collections.defaultdict(float)
        for ranking in (lexical, dense):
            for rank, i in enumerate(ranking, 1):
                scores[i] += 1 / (60 + rank)
        return [self.chunks[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]

    def answer(self, query):
        normalized = " ".join(tokens(query))
        if not normalized:
            raise ValueError("Question must contain words")
        entries = self.cached_entries()
        if normalized in entries:
            return {**entries[normalized], "cache_hit": True}
        # Semantic reuse is opt-in and limited to the same immutable document index.
        if self.encoder:
            vec = self.embed(query)
            for previous, result in entries.items():
                if cosine(vec, self.embed(previous)) >= 0.97:
                    return {**result, "cache_hit": True}
        hits = self.retrieve(query)
        result = {"answer": "\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(hits, 1)),
                  "sources": [path for path, _ in hits]}
        self.remember(normalized, result)
        return {**result, "cache_hit": False}

    def generate(self, query):
        # Explicit opt-in. Sends retrieved excerpts to the configured provider.
        base = os.environ["LLM_BASE_URL"].rstrip("/")
        model = os.environ["LLM_MODEL"]
        key = os.environ["LLM_API_KEY"]
        hits = self.retrieve(query)
        context = "\n".join(f"[{i}] {text}" for i, (_, text) in enumerate(hits, 1))
        body = json.dumps({"model": model, "stream": True, "messages": [
            {"role": "system", "content": "Answer using the supplied excerpts. Cite sources as [1], [2]. Say when evidence is insufficient."},
            {"role": "user", "content": "Excerpts:\n" + context + "\nQuestion: " + query}
        ]}).encode()
        req = urllib.request.Request(base + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
        def chunks():
            with urllib.request.urlopen(req, timeout=60) as response:
                for raw in response:
                    line = raw.decode().strip()
                    if line == "data: [DONE]":
                        break
                    if line.startswith("data: "):
                        event = json.loads(line[6:])
                        for choice in event.get("choices", []):
                            if choice.get("delta", {}).get("content"):
                                yield choice["delta"]["content"]
        return chunks(), [path for path, _ in hits]


def serve(app, port, llm=False):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path not in ("/query", "/stream"):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("Invalid body size")
                query = json.loads(self.rfile.read(size))["question"]
                if llm:
                    chunks, sources = app.generate(query)
                    if self.path == "/query":
                        result = {"answer": "".join(chunks), "sources": sources}
                else:
                    result = app.answer(query)
            except (ValueError, TypeError, KeyError) as exc:
                self.send_error(400, str(exc))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if self.path == "/stream" else "application/json")
            self.end_headers()
            if self.path == "/stream":
                for line in chunks if llm else result["answer"].splitlines():
                    self.wfile.write(("data: " + json.dumps({"text": line}) + "\n\n").encode())
                    self.wfile.flush()
                self.wfile.write(("data: " + json.dumps({"sources": sources if llm else result["sources"]}) + "\n\n").encode())
            else:
                self.wfile.write(json.dumps(result).encode())
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--llm", action="store_true")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("question", nargs="?", default="How do I retry a failed job?")
    args = parser.parse_args()
    app = Assistant(args.docs, args.semantic)
    if args.serve:
        serve(app, args.port, args.llm)
    else:
        print(json.dumps(app.answer(args.question), indent=2))


if __name__ == "__main__":
    main()
