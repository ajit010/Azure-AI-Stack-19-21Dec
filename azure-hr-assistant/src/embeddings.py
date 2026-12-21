import argparse
import json
import math
import os
import re
from pathlib import Path
from dotenv import load_dotenv

from azure.identity import AzureCliCredential, get_bearer_token_provider
from openai import OpenAI

load_dotenv()

OUT = Path(__file__).resolve().parents[1] / "output"
SOURCE = OUT / "policies.json"
CACHE = OUT / "policy_vectors.json"
MODEL = "text-embedding-3-small"
DIM = 1536

def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Vector dimensions differ.")
    length = math.hypot(*a) * math.hypot(*b)
    if not length:
        raise ValueError("Zero vector has no direction.")
    return sum(x * y for x, y in zip(a, b)) / length

def chunks():
    docs = json.loads(SOURCE.read_text(encoding="utf-8"))
    rows = []
    for doc in docs:
        parts = re.split(r"\b((?:PRB|LEV|WFH|TRV|INS)-\d{2})\b", doc["text"])
        for code, body in zip(parts[1::2], parts[2::2]):
            text = body.strip(" |\n\t")
            if not text:
                raise ValueError(f"Empty rule: {code}")
            rows.append(dict(id=code, source=doc["source"], page=doc["page"], text=text))
    expected = "PRB-01 LEV-01 LEV-02 LEV-03 WFH-01 WFH-02 TRV-01 TRV-02 INS-01 INS-02"
    if sorted(r["id"] for r in rows) != sorted(expected.split()):
        raise ValueError("Check the ten rule IDs in policies.json.")
    return rows

def embed(client, texts):
    result = client.embeddings.create(model=MODEL, input=texts, encoding_format="float")
    data = sorted(result.data, key=lambda item: item.index)
    if [item.index for item in data] != list(range(len(texts))):
        raise ValueError("Unexpected embedding count or order.")
    if any(len(item.embedding) != DIM for item in data):
        raise ValueError("Expected 1536 dimensions. Check the deployment.")
    return [item.embedding for item in data]

def words(text):
    return set(re.findall(r"[a-z]+-\d+|[a-z0-9]+", text.lower()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["demo", "build", "search"])
    parser.add_argument("question", nargs="?")
    args = parser.parse_args()

    if args.mode == "demo":
        for name, v in [("A", [4, 1]), ("B", [1, 4]), ("C", [0, 5])]:
            print(name, round(cosine([1, 0], v), 4))
        return

    rows = chunks()
    url = os.environ["AZURE_OPENAI_BASE_URL"].rstrip("/") + "/"
    if args.mode == "search":
        if not args.question or not args.question.strip():
            parser.error("Supply a question in double quotes.")
        saved = json.loads(CACHE.read_text(encoding="utf-8"))
        if (saved["url"] != url or saved["deployment"] != MODEL
                or saved["rows"] != rows or len(saved["vectors"]) != len(rows)):
            raise ValueError("Inputs changed. Run build again.")

    token = get_bearer_token_provider(AzureCliCredential(), "https://ai.azure.com/.default")
    with OpenAI(api_key=token, base_url=url, timeout=45, max_retries=2) as client:
        if args.mode == "build":
            vectors = embed(client, [r["text"] for r in rows])
            payload = dict(url=url, deployment=MODEL, rows=rows, vectors=vectors)
            CACHE.write_text(json.dumps(payload), encoding="utf-8")
            print("Rules:", len(rows), "Dimensions:", len(vectors[0]))
            print(rows[0]["id"], "First six values:", vectors[0][:6])
            print("Saved:", CACHE)
            return
        query = embed(client, [args.question])[0]

    terms = words(args.question)
    scores = []
    for r, v in zip(rows, saved["vectors"]):
        hits = len(terms & words(r["id"] + " " + r["text"]))
        scores.append((hits, cosine(query, v), r))

    for title, col in [("Word overlap", 0), ("Cosine similarity", 1)]:
        print("\n" + title)
        for item in sorted(scores, key=lambda x: x[col], reverse=True)[:3]:
            r = item[2]
            print(f"{item[col]:.4f}  {r['id']}  {r['source']} p.{r['page']}")
            print(r["text"])

if __name__ == "__main__":
    main()
