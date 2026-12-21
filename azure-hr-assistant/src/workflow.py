import argparse
import asyncio
import json
import os
from typing import Never
from agent_framework import WorkflowBuilder, WorkflowContext, executor
from azure.identity import AzureCliCredential, get_bearer_token_provider
from azure.search.documents import SearchClient
from openai import OpenAI
import hr_search as search
import rag
from dotenv import load_dotenv

load_dotenv()

## Enhanced version of Prompt with Instructions

PROMPTS = {
    "v1": rag.RULES,
    "v2": rag.RULES + """
Check every part of the question before answering.
For eligibility questions, identify the applicable condition and its consequence.
Give a direct answer first, then a short reason. Use at most two sentences.
If evidence for any part is missing, return insufficient."""
}


## Function Performs the Hybrid retrieval 

def lookup(question, top):
    endpoint = os.environ["AZURE_SEARCH_ENDPOINT"].rstrip("/")
    with SearchClient(endpoint, search.INDEX, AzureCliCredential()) as client:
        return search.retrieve(client, question, mode="hybrid", top=top)


## Draft the question , Use Authentication with LLM endpoint and OpenAI endpoints
## Azure CLI authentication --- az login --use-device-code

def draft(question, evidence, variant):
    url = os.getenv("AZURE_CHAT_BASE_URL") or os.environ["AZURE_OPENAI_BASE_URL"]
    token = get_bearer_token_provider(AzureCliCredential(), "https://ai.azure.com/.default")
    payload = {"question": question, "policies": [
        {"id": key, "text": row["content"]} for key, row in evidence.items()
    ]}
    with OpenAI(api_key=token, base_url=url, timeout=45, max_retries=2) as ai:
        result = ai.responses.create(
            model=os.getenv("AZURE_DEPLOYMENT", "gpt-5.4-mini"),
            instructions=PROMPTS[variant], input=json.dumps(payload),
            text={"format": rag.FORMAT}, store=False, max_output_tokens=1200)
    if result.status != "completed" or not result.output_text:
        raise ValueError("Incomplete response or refusal")
    return json.loads(result.output_text)

@executor
async def retrieve(state: dict, ctx: WorkflowContext[dict]):
    if state["demo"]:
        hits = [{"id": "LEV-03", "source": "Leave_Policy.pdf", "page": 1,
                 "content": "Employees may carry forward up to 10 unused annual leave days."}]
    else:
        hits = await asyncio.to_thread(lookup, state["question"], state["top"])
    state["evidence"] = {h["id"]: h for h in hits}
    print("1 Retrieve:", list(state["evidence"]))
    await ctx.send_message(state)


## Define the generation executor 

## employee questions, retireve evidence + request prompt variants
## Invoke Azure OpenAI 

@executor
async def generate(state: dict, ctx: WorkflowContext[dict]):
    state["drafts"] = {}
    for v in state["variants"]:
        if not state["evidence"]:
            data = {"status": "insufficient", "answer": "", "ids": []}
            print("2 Generate:", v, "skipped, no results")
        elif state["demo"]:
            key = "LEV-99" if state["bad"] else "LEV-03"
            data = {"status": "answered", "answer": "Up to 10 days.", "ids": [key]}
            print("2 Generate: simulated", data["ids"])
        else:
            data = await asyncio.to_thread(draft, state["question"], state["evidence"], v)
            print("2 Generate:", v, data["status"], data["ids"])
        state["drafts"][v] = data
    await ctx.send_message(state)

@executor
async def validate(state: dict, ctx: WorkflowContext[dict]):
    state["checked"] = {}
    for v, data in state["drafts"].items():
        checked = rag.validate(data, state["evidence"])
        print("3 Validate:", v, checked[0])
        state["checked"][v] = checked
    await ctx.send_message(state)

@executor
async def respond(state: dict, ctx: WorkflowContext[Never, dict]):
    output = {}
    for v, (status, answer, ids) in state["checked"].items():
        print("4 Respond:", v, status.upper(), answer)
        for key in ids:
            row = state["evidence"][key]
            print(f"[{key}] {row['source']}, page {row['page']}")
            print(row["content"])
        output[v] = {"status": status, "answer": answer, "ids": ids}
    await ctx.yield_output(output)

def build():
    return (WorkflowBuilder(start_executor=retrieve)
            .add_edge(retrieve, generate)
            .add_edge(generate, validate)
            .add_edge(validate, respond)
            .build())

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["demo", "ask", "compare", "batch"])
    p.add_argument("question", nargs="?")
    p.add_argument("--top", type=int, choices=range(1, 11), default=3)
    p.add_argument("--bad", action="store_true")
    args = p.parse_args()
    if args.bad and args.mode != "demo":
        p.error("--bad works only with demo")
    if args.mode in ("ask", "compare") and not (args.question or "").strip():
        p.error("Supply a question in double quotes.")
    variants = ["v1", "v2"] if args.mode in ("compare", "batch") else ["v1"]
    cases = rag.CASES if args.mode == "batch" else [(args.question, None)]
    if args.mode == "demo":
        print("OFFLINE DEMO")
        cases = [(rag.CASES[1][0], None)]
    flow = build()
    passed = {v: 0 for v in variants}
    for question, expected in cases:
        print("\nQuestion:", question)
        state = dict(question=question, top=args.top, variants=variants,
                     demo=args.mode == "demo", bad=args.bad)
        result = await flow.run(state)
        output, = result.get_outputs()
        if args.mode == "batch":
            for v, item in output.items():
                target = "answered" if expected else "insufficient"
                ok = item["status"] == target and set(item["ids"]) == expected
                passed[v] += int(ok)
                print(v, "PASS" if ok else "CHECK", "expected IDs:", sorted(expected))
    if args.mode == "batch":
        for v in variants:
            print(f"{v}: {passed[v]}/{len(cases)} status and citation checks")

if __name__ == "__main__":
    asyncio.run(main())
