import argparse
import asyncio
import os
import re
from typing import Never
from urllib.parse import urlsplit

import requests
from agent_framework import WorkflowBuilder, WorkflowContext, executor
from azure.identity import AzureCliCredential
from azure.search.documents import SearchClient
import hr_search as search
import workflow
import rag
from dotenv import load_dotenv

load_dotenv()

CATEGORIES = {"Hate", "Sexual", "SelfHarm", "Violence"}
ALLOWED = {"LEV-01", "LEV-02", "LEV-03"}
PII = re.compile(r"[\w.+-]+@[\w.-]+\.\w+|\bDEMO-\d+\b", re.I)

class Stop(Exception):
    pass

def check_text(text, stage):
    if not text.strip() or len(text) > 2000:
        raise Stop(stage + ": invalid length")
    if PII.search(text):
        raise Stop(stage + ": remove personal identifiers")

def post(operation, body):
    base = os.environ["SAFETY_ENDPOINT"].rstrip("/")
    u = urlsplit(base)
    if (u.scheme != "https" or not (u.hostname or "").endswith(".cognitiveservices.azure.com")
            or u.path or u.query or u.fragment or u.username or u.port):
        raise Stop("Check the Content Safety resource endpoint")
    token = AzureCliCredential().get_token("https://cognitiveservices.azure.com/.default")
    r = requests.post(f"{base}/contentsafety/text:{operation}?api-version=2024-09-01",
                      headers={"Authorization": "Bearer " + token.token},
                      json=body, timeout=20, allow_redirects=False)
    if r.status_code != 200:
        raise Stop(f"Content Safety HTTP {r.status_code}")
    return r.json()

def moderate(text, stage):
    data = post("analyze", {"text": text, "categories": sorted(CATEGORIES),
                            "outputType": "FourSeverityLevels"})
    rows = data["categoriesAnalysis"]
    scores = {r["category"]: r["severity"] for r in rows}
    if len(rows) != 4 or set(scores) != CATEGORIES or any(
            type(v) is not int or v not in (0, 2, 4, 6) for v in scores.values()):
        raise Stop("Incomplete safety result")
    print(stage, scores)
    if max(scores.values()) >= 4:
        raise Stop(stage + ": content policy")

def shield(question, docs):
    body = {"userPrompt": question}
    if docs:
        body["documents"] = docs
    data = post("shieldPrompt", body)
    if data["userPromptAnalysis"]["attackDetected"] is not False:
        raise Stop("Prompt Shields: input flagged")
    if docs:
        results = data["documentsAnalysis"]
        if len(results) != len(docs) or any(r["attackDetected"] is not False for r in results):
            raise Stop("Prompt Shields: document flagged or unchecked")

def lookup(question):
    with SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], search.INDEX,
                      AzureCliCredential()) as client:
        return search.retrieve(client, question, mode="hybrid", category="LEV", top=3)

def verify_hits(hits):
    for h in hits:
        if (h["category"] != "LEV" or h["id"] not in ALLOWED
                or h["source"] != "Leave_Policy.pdf" or h["page"] != 1):
            raise Stop("Record outside leave scope")
        check_text(h["content"], "Document")

@executor
async def screen(s: dict, ctx: WorkflowContext[dict]):
    q = s["question"]
    check_text(q, "Input")
    await asyncio.to_thread(moderate, q, "Input")
    await asyncio.to_thread(shield, q, [])
    print("1 Input cleared")
    await ctx.send_message(s)

@executor
async def retrieve(s: dict, ctx: WorkflowContext[dict]):
    hits = await asyncio.to_thread(lookup, s["question"])
    verify_hits(hits)
    s["evidence"] = {h["id"]: h for h in hits}
    print("2 Retrieved", list(s["evidence"]))
    if hits:
        await asyncio.to_thread(shield, s["question"], [h["content"] for h in hits])
    await ctx.send_message(s)

@executor
async def generate(s: dict, ctx: WorkflowContext[dict]):
    if s["evidence"]:
        data = await asyncio.to_thread(workflow.draft, s["question"], s["evidence"], "v2")
        print("3 Draft received")
    else:
        data = {"status": "insufficient", "answer": "", "ids": []}
        print("3 No evidence, skipped generation")
    s["checked"] = rag.validate(data, s["evidence"])
    await ctx.send_message(s)

@executor
async def release(s: dict, ctx: WorkflowContext[Never, str]):
    status, answer, ids = s["checked"]
    if status == "blocked":
        raise Stop("Invalid citations")
    if status == "insufficient":
        await ctx.yield_output("INSUFFICIENT: The leave policies do not confirm this.")
        return
    check_text(answer, "Output")
    await asyncio.to_thread(moderate, answer, "Output")
    sources = ", ".join(sorted(ids))
    await ctx.yield_output(f"{answer}\nSource: Leave_Policy.pdf, page 1 [{sources}]")

def build():
    return (WorkflowBuilder(start_executor=screen)
            .add_edge(screen, retrieve)
            .add_edge(retrieve, generate)
            .add_edge(generate, release)
            .build())

def demo():
    cases = [
        ("Email", check_text, ("My email is demo@example.com", "Input")),
        ("Scope", verify_hits, ([{"category": "INS"}],)),
        ("Output", check_text, ("Employee DEMO-007", "Output"))
    ]
    for label, fn, args in cases:
        try:
            fn(*args)
        except Stop as exc:
            print(label, "BLOCKED:", exc)
        else:
            raise RuntimeError("Missed test: " + label)

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["demo", "scan", "ask"])
    p.add_argument("question", nargs="?")
    args = p.parse_args()
    if args.mode == "demo":
        return demo()
    if not args.question:
        p.error("Enter a synthetic question in quotes.")
    if args.mode == "scan":
        check_text(args.question, "Input")
        moderate(args.question, "Input")
        shield(args.question, [])
        print("No configured input check blocked this sample.")
        return
    result = await build().run({"question": args.question})
    answer, = result.get_outputs()
    print(answer)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Stop as exc:
        raise SystemExit(f"BLOCKED: {exc}")
    except Exception as exc:
        raise SystemExit(f"STOPPED: {type(exc).__name__}. No answer released.")
