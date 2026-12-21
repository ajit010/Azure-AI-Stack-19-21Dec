import argparse
import json
import math
import os
from azure.identity import AzureCliCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes import models as m
from azure.search.documents.models import VectorizedQuery
from openai import OpenAI
import embeddings as emb
from dotenv import load_dotenv

load_dotenv()

INDEX = os.getenv("AZURE_SEARCH_INDEX", "hr-policy-index")
FIELDS = ["id", "source", "page", "category", "content"]
CATEGORIES = ["PRB", "LEV", "WFH", "TRV", "INS"]

def schema():
    fields = [
        m.SimpleField(name="id", type="Edm.String", key=True, filterable=True),
        m.SimpleField(name="source", type="Edm.String", filterable=True),
        m.SimpleField(name="page", type="Edm.Int32"),
        m.SimpleField(name="category", type="Edm.String", filterable=True, facetable=True),
        m.SearchableField(name="content", type="Edm.String"),
        m.SearchField(name="vector", type="Collection(Edm.Single)", searchable=True,
                      retrievable=False, vector_search_dimensions=emb.DIM,
                      vector_search_profile_name="hr-profile")
    ]
    vector = m.VectorSearch(
        algorithms=[m.HnswAlgorithmConfiguration(
            name="hr-hnsw", parameters=m.HnswParameters(metric="cosine"))],
        profiles=[m.VectorSearchProfile(
            name="hr-profile", algorithm_configuration_name="hr-hnsw")]
    )
    semantic = m.SemanticSearch(configurations=[
        m.SemanticConfiguration(name="hr-semantic",
            prioritized_fields=m.SemanticPrioritizedFields(
                content_fields=[m.SemanticField(field_name="content")]))
    ])
    return m.SearchIndex(name=INDEX, fields=fields, vector_search=vector,
                         semantic_search=semantic)

def embedding_url():
    return os.environ["AZURE_OPENAI_BASE_URL"].rstrip("/") + "/"

def upload(client):
    saved = json.loads(emb.CACHE.read_text(encoding="utf-8"))
    rows, vectors = saved["rows"], saved["vectors"]
    if (rows != emb.chunks() or len(rows) != len(vectors)
            or saved["deployment"] != emb.MODEL or saved["url"] != embedding_url()):
        raise ValueError("Module 4 inputs changed. Run embeddings.py build again.")
    docs = []
    for row, v in zip(rows, vectors):
        if len(v) != emb.DIM or not all(map(math.isfinite, v)) or not any(v):
            raise ValueError("Invalid vector for " + row["id"])
        docs.append(dict(id=row["id"], source=row["source"], page=row["page"],
                         category=row["id"].split("-")[0], content=row["text"], vector=v))
    results = client.upload_documents(documents=docs)
    failed = [(r.key, r.error_message) for r in results if not r.succeeded]
    if failed or len(results) != len(docs):
        raise RuntimeError(f"Check upload: {failed}")
    print("Accepted:", len(results))

def question_vector(question):
    token = get_bearer_token_provider(AzureCliCredential(), "https://ai.azure.com/.default")
    with OpenAI(api_key=token, base_url=embedding_url(), timeout=45, max_retries=2) as ai:
        return emb.embed(ai, [question])[0]

def retrieve(client, question, mode="hybrid", category=None, top=3):
    if mode not in ("keyword", "vector", "hybrid", "semantic"):
        raise ValueError("Unknown search mode")
    if category is not None and category not in CATEGORIES:
        raise ValueError("Unknown category")
    options = dict(select=FIELDS, top=top)
    if category:
        options["filter"] = f"category eq '{category}'"
    if mode != "vector":
        options.update(search_text=question, search_fields=["content"])
    if mode != "keyword":
        options["vector_queries"] = [VectorizedQuery(
            vector=question_vector(question), fields="vector",
            k_nearest_neighbors=50 if mode == "semantic" else 10)]
    if mode == "semantic":
        options.update(query_type="semantic", semantic_configuration_name="hr-semantic")
    return list(client.search(**options))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["create", "upload", "check", "keyword",
                                    "vector", "hybrid", "semantic"])
    p.add_argument("question", nargs="?")
    p.add_argument("--category", choices=CATEGORIES)
    args = p.parse_args()
    endpoint = os.environ["AZURE_SEARCH_ENDPOINT"].rstrip("/")
    credential = AzureCliCredential()
    if args.mode == "create":
        with SearchIndexClient(endpoint, credential) as admin:
            print("Created:", admin.create_index(schema()).name)
        return
    with SearchClient(endpoint, INDEX, credential) as client:
        if args.mode == "upload":
            return upload(client)
        if args.mode == "check":
            result = client.search(search_text="*", facets=["category,count:5"],
                                   select=["id"], top=20, include_total_count=True)
            ids = sorted(r["id"] for r in result)
            print("Count:", result.get_count())
            print("IDs:", ids)
            print("Categories:", result.get_facets())
            if ids != sorted(r["id"] for r in emb.chunks()):
                raise ValueError("Index differs from the ten rules. Recheck after indexing.")
            return
        if not args.question or not args.question.strip():
            p.error("Enter a question in double quotes.")
        hits = retrieve(client, args.question, args.mode, args.category)
        if not hits:
            print("No matching documents.")
        for rank, hit in enumerate(hits, 1):
            print(rank, hit["id"], hit["source"], "page", hit["page"])
            print("Score:", hit.get("@search.score"))
            if args.mode == "semantic":
                print("Reranker:", hit.get("@search.reranker_score"))
            print(hit["content"])

if __name__ == "__main__":
    main()
