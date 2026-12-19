# Azure AI Stack · Day 1
## Build an HR knowledge assistant

**Participant lab guide** · Windows · VS Code · Command Prompt · Python 3.12

> **Employee question**  
> “Can I carry all 24 unused annual leave days into next year?”
>
> Start with a model that has no company policy. Add one rule, then extract the full policy from a PDF. Compare what the assistant can support at each stage.

[Setup](#setup) · [Foundry](#lab-1) · [Azure OpenAI](#lab-2) · [Document Intelligence](#lab-3) · [Day 2 handoff](#day-2-handoff) · [Troubleshooting](#troubleshooting)

| Lab | What you will build | How to check it |
|---|---|---|
| 01 | A Foundry project | You can open the project and inspect two models. |
| 02 | A Python HR assistant | It cites LEV-01 and flags a missing carry-forward rule. |
| 03 | A document extraction workflow | It reads the missing rule from a PDF and cites LEV-03. |

## Setup

Use [Python 3.12](https://www.python.org/downloads/windows/), [VS Code](https://code.visualstudio.com/), the [Python extension](https://marketplace.visualstudio.com/items?itemName=ms-python.python) and [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli-windows). You need an Azure subscription with permission to use the lab resources and sufficient model quota.

> [!IMPORTANT]
> If your trainer provides shared resources, use the assigned project, deployment and endpoints. Skip duplicate provisioning. Azure usage can incur charges. Use only the fictional documents in this guide. Never publish credentials, tokens or employee records.

### Create your workspace

Open **Command Prompt** and run the following commands once.

```cmd
cd /d "%USERPROFILE%"
mkdir azure-hr-assistant
cd azure-hr-assistant
mkdir src
code .
```

In VS Code, choose **Terminal → New Terminal** and select **Command Prompt**. Keep this terminal in the project root for every command below.

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install openai==3.73.0 azure-identity==1.27.1 azure-ai-documentintelligence==1.0.2 reportlab==5.1.3 pypdf==7.4.1
python -m pip check
az login
az account show --query "{Name:name,State:state}" -o table
```

Choose the intended subscription during sign-in. Check for `No broken requirements found` and an enabled subscription. In **Python: Select Interpreter**, select the project’s `.venv`.

### Generate the sample documents

Expand the section below. Create the named file in VS Code, copy the entire code block and save. All three programs are included in this guide.

<details>
<summary><strong>Program 1 · <code>prepare_data.py</code></strong> — expand to copy</summary>

```python
from pathlib import Path
from textwrap import wrap
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader

root = Path(__file__).resolve().parent
for folder in ("data/policies", "data/expenses", "output", "src"):
    (root / folder).mkdir(parents=True, exist_ok=True)

policies = {
    "Employee_Handbook": [
        "PRB-01 | Probation lasts six months from the joining date."],
    "Leave_Policy": [
        "LEV-01 | Employees receive 24 annual leave days per calendar year.",
        "LEV-02 | Employees receive 12 sick leave days per calendar year.",
        "LEV-03 | Employees may carry forward up to 10 unused annual leave days."],
    "WFH_Policy": [
        "WFH-01 | After probation, employees may work from home two days per week.",
        "WFH-02 | During probation, working from home requires HR approval."],
    "Travel_Policy": [
        "TRV-01 | International travel during probation requires prior written HR approval for reimbursement.",
        "TRV-02 | Submit travel expense claims within 30 days after the trip ends."],
    "Insurance_Policy": [
        "INS-01 | Family medical coverage is INR 500,000 per year.",
        "INS-02 | Parents can be added for an extra premium."]
}

def make(folder, name, rows):
    path = root / "data" / folder / (name + ".pdf")
    pdf = Canvas(str(path), pagesize=A4)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(48, 780, name.replace("_", " "))
    pdf.setFont("Helvetica", 11)
    pdf.drawString(48, 750, "Contoso Enterprises | Synthetic training data")
    y = 700
    for row in rows:
        for line in wrap(row, width=78):
            pdf.drawString(48, y, line)
            y -= 18
        y -= 14
    pdf.save()
    doc = PdfReader(path)
    text = " ".join(doc.pages[0].extract_text().split())
    assert len(doc.pages) == 1 and all(row in text for row in rows)
    print("PASS", path.name)

for name, rows in policies.items():
    make("policies", name, rows)

make("expenses", "Expense_Invoice", [
    "Vendor: Cedar Hotel", "Bill to: Contoso Enterprises",
    "Invoice number: INV-101", "Invoice date: 2026-06-12",
    "Room charge: INR 6,000", "Tax: INR 600", "Total due: INR 6,600"])
make("expenses", "Reimbursement_Form", [
    "Claim ID: CLM-101", "Employee ID: DEMO-007",
    "Trip type: International", "Employment status: On probation",
    "Trip end date: 2026-06-12", "Submission date: 2026-06-22",
    "Invoice number: INV-101", "Amount claimed: INR 6,600",
    "Prior written HR approval: Not provided"])
```

</details>


```cmd
python prepare_data.py
```

**Checkpoint** · Look for seven `PASS` lines. Open `data/policies/Leave_Policy.pdf` and locate LEV-01 and LEV-03. Keep the five policies separate from the two files in `data/expenses/`.

<a id="lab-1"></a>

## Lab 1 · Microsoft Foundry

1. In the [Azure portal](https://portal.azure.com), open **Resource groups → Create**. Select the lab subscription and name the group `rg-hr-ai-lab`. Use East US 2 if supported. Select **Review + create**, then **Create**.
2. Open [Microsoft Foundry](https://ai.azure.com). In the project selector, choose **Create new project**. Enter `hr-assistant-project`.
3. Under **Advanced options**, select the lab resource group and a supported location. Create the project. Record its parent Foundry resource name.
4. Open **Build → Catalog → Model Catalog**. Compare the two model cards below. Check available capacity under **Manage → Quota**.

| Model | Purpose | When to deploy |
|---|---|---|
| `gpt-5.4-mini` | Generate answers using policy text | Lab 2 |
| `text-embedding-3-small` | Compare the meaning of questions and policies | Day 2 |

**Checkpoint** · Locate the Foundry resource in Azure and the HR project in Foundry. A catalogue listing alone does not guarantee deployment capacity.

<a id="lab-2"></a>

## Lab 2 · Azure OpenAI

### Deploy and test the model

1. Open the chat model card and choose **Deploy → Custom settings**. Use deployment name `hr-chat`. Select **Global Standard** if available and permitted. Review quota, cost and filtering before selecting **Deploy**.
2. In **Build → Models**, verify **Succeeded**. Open the playground. Start a fresh conversation for each test.

| Test | Prompt | What to look for |
|---|---|---|
| Baseline | How many annual leave days does Contoso provide? | A specific number needs evidence. |
| Grounded | Use only LEV-01. Employees receive 24 annual leave days per calendar year. How many days do I receive? Cite the rule. | 24 days, LEV-01 |
| Missing evidence | Use only LEV-01. Employees receive 24 annual leave days per year. Can I carry them all forward? Say if the rule is missing. | The excerpt gives no carry-forward limit. |

### Connect Python

On the Foundry resource, check **Access control (IAM)** for inference access such as **Foundry User**. Ask the lab administrator for access if needed. Copy the Azure OpenAI base URL from the deployment details. Use the URL ending in `/openai/v1/`, without a project path or a trailing `responses` operation.

Replace `YOUR-RESOURCE` with your actual resource name. If you use a shared deployment, set its exact name below.

```cmd
set "AZURE_OPENAI_BASE_URL=https://YOUR-RESOURCE.openai.azure.com/openai/v1/"
set "AZURE_DEPLOYMENT=hr-chat"
```

<details>
<summary><strong>Program 2 · <code>src/chat.py</code></strong> — expand to copy</summary>

```python
import argparse
import json
import os
from openai import OpenAI
from azure.identity import AzureCliCredential, get_bearer_token_provider

QUESTION = "How many annual leave days does Contoso give me each year?"
POLICY = "LEV-01 | Employees receive 24 annual leave days per calendar year."
RULES = ("You are Contoso's HR assistant. Use only the policy evidence or tool "
         "results provided. Cite the policy ID exactly. If evidence is missing, "
         "say you cannot confirm. Never guess or approve requests.")
FORMAT = {
    "type": "json_schema", "name": "leave_answer", "strict": True,
    "schema": {
        "type": "object",
        "properties": {"days": {"type": ["integer", "null"]},
                       "source": {"type": ["string", "null"]}},
        "required": ["days", "source"], "additionalProperties": False
    }
}
TOOL = {
    "type": "function", "name": "get_annual_leave_policy",
    "description": "Read Contoso's annual leave policy.", "strict": True,
    "parameters": {"type": "object", "properties": {},
                   "required": [], "additionalProperties": False}
}

def get_annual_leave_policy():
    return POLICY

def connect():
    token = get_bearer_token_provider(AzureCliCredential(), "https://ai.azure.com/.default")
    return OpenAI(api_key=token, base_url=os.environ["AZURE_OPENAI_BASE_URL"],
                  timeout=45, max_retries=2)

def ask(client, items, **options):
    result = client.responses.create(
        model=os.getenv("AZURE_DEPLOYMENT", "hr-chat"), instructions=RULES,
        input=items, store=False, max_output_tokens=1200, **options)
    if result.usage:
        print("Tokens in/out:", result.usage.input_tokens, result.usage.output_tokens)
    if result.status != "completed":
        raise ValueError(f"{result.status}: {result.incomplete_details or result.error}")
    if not result.output_text and not any(x.type == "function_call" for x in result.output):
        raise ValueError("No answer. Check for a refusal or content filter.")
    return result

def run(client, mode):
    prompt = QUESTION
    if mode in ("grounded", "follow", "json"):
        prompt = POLICY + "\n" + QUESTION
    items = [{"role": "user", "content": prompt}]

    if mode == "json":
        response = ask(client, items, text={"format": FORMAT})
        data = json.loads(response.output_text)
        print(data)
        if data != {"days": 24, "source": "LEV-01"}:
            raise ValueError("Answer failed the known policy test.")
        print("PASS: policy matches")
        return

    if mode == "tool":
        result = ask(client, items, tools=[TOOL], tool_choice="required",
                     parallel_tool_calls=False)
        calls = [x for x in result.output if x.type == "function_call"]
        if len(calls) != 1 or calls[0].name != TOOL["name"]:
            raise ValueError("Unexpected tool request")
        call = calls[0]
        if json.loads(call.arguments) != {}:
            raise ValueError("Unexpected arguments")
        print("Python executing:", call.name)
        items.extend(result.output)
        items.append({"type": "function_call_output", "call_id": call.call_id,
                      "output": get_annual_leave_policy()})

    answer = ask(client, items).output_text
    print(answer)
    if mode == "follow":
        items.append({"role": "assistant", "content": answer})
        items.append({"role": "user", "content": "Can I carry all of them forward?"})
        print(ask(client, items).output_text)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["baseline", "grounded", "follow", "json", "tool"])
    mode = parser.parse_args().mode
    with connect() as client:
        run(client, mode)
```

</details>


Run these commands one at a time. Compare the answers and the input/output token counts.

```cmd
python src\chat.py baseline
python src\chat.py grounded
python src\chat.py follow
python src\chat.py json
python src\chat.py tool
```

| Mode | Expected behaviour |
|---|---|
| `baseline` | Acknowledge missing evidence. Treat a guessed number as a failed test. |
| `grounded` | Answer 24 days and cite LEV-01. |
| `follow` | Understand “them” but leave carry-forward unconfirmed. |
| `json` | Print `PASS: policy matches` after Python verifies the known values. |
| `tool` | Print `Python executing: get_annual_leave_policy`, then answer using the result. |

**Checkpoint** · The tool example uses two model calls. Python checks and runs a local read-only function between them. The JSON example checks one known answer. Actual model wording and token counts may vary.

<a id="lab-3"></a>

## Lab 3 · Document Intelligence

### Generate the invoice and connect the service

Save the program below beside `src/chat.py`. It imports the previous program for the final question.

<details>
<summary><strong>Program 3 · <code>src/extract.py</code></strong> — expand to copy</summary>

```python
import argparse
import json
import os
from pathlib import Path
from azure.identity import AzureCliCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
import chat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
EXP = ROOT / "data/expenses"
INV = EXP / "Hotel_Table.pdf"
INDEX = OUT / "policies.json"
SOURCES = {
    "Employee_Handbook": ["PRB-01"],
    "Leave_Policy": ["LEV-01", "LEV-02", "LEV-03"],
    "WFH_Policy": ["WFH-01", "WFH-02"],
    "Travel_Policy": ["TRV-01", "TRV-02"],
    "Insurance_Policy": ["INS-01", "INS-02"]
}

def prepare():
    EXP.mkdir(parents=True, exist_ok=True)
    p = Canvas(str(INV), pagesize=A4)
    p.setFont("Helvetica-Bold", 18)
    p.drawString(55, 775, "Cedar Hotel")
    p.drawString(400, 775, "INVOICE")
    p.setFont("Helvetica", 12)
    p.drawString(55, 725, "Bill to: Contoso Enterprises")
    p.drawString(340, 725, "Invoice No: INV-101")
    p.drawString(340, 700, "Invoice date: 2026-06-12")
    rows = [("Description", "Qty", "Rate (INR)", "Amount (INR)"),
            ("Hotel room", "2", "3,000.00", "6,000.00")]
    p.grid([55, 235, 300, 410, 540], [565, 605, 645])
    for y, row in zip([620, 580], rows):
        for x, value in zip([65, 245, 310, 420], row):
            p.drawString(x, y, value)
    p.drawString(330, 530, "Tax: INR 600.00")
    p.drawString(330, 505, "Invoice Total: INR 6,600.00")
    p.drawString(55, 420, "Receipt attached")
    p.rect(165, 418, 12, 12)
    p.drawString(55, 80, "Synthetic training invoice")
    p.save()
    print(INV)

def analyze(client, path, model, name, **options):
    with path.open("rb") as f:
        result = client.begin_analyze_document(model, body=f, **options).result()
    target = OUT / (name + ".json")
    target.write_text(json.dumps(result.as_dict(), indent=2, default=str,
                                 ensure_ascii=False), encoding="utf-8")
    print(path.name, "->", target.name)
    return result

def policies(client):
    records = []
    for name, codes in SOURCES.items():
        path = ROOT / "data/policies" / (name + ".pdf")
        r = analyze(client, path, "prebuilt-layout", name)
        text = " ".join(r.content.split())
        if len(r.pages) != 1 or not all(code in text for code in codes):
            raise ValueError("Check extraction: " + name)
        records.append({"source": path.name, "page": 1, "text": text})
    temp = INDEX.with_suffix(".tmp")
    temp.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(INDEX)
    print("Exported", len(records), "policies")

def invoice(client):
    r = analyze(client, INV, "prebuilt-invoice", "invoice")
    if len(r.documents or []) != 1:
        print("REVIEW: expected one invoice")
        return
    fields = r.documents[0].fields or {}
    for key in ("VendorName", "InvoiceId", "InvoiceDate", "TotalTax", "InvoiceTotal"):
        field = fields.get(key)
        print(key, field.content if field else None, field.confidence if field else None)
    number = fields.get("InvoiceId")
    total = fields.get("InvoiceTotal")
    money = total.value_currency if total else None
    ok = (number and number.value_string == "INV-101"
          and (number.confidence or 0) >= 0.90
          and total and (total.confidence or 0) >= 0.90
          and money and money.currency_code == "INR" and money.amount == 6600)
    print("PASS: ID and total only" if ok else "REVIEW: check ID, total and currency")

def inspect_form(client, mode):
    path = INV if mode == "table" else EXP / "Reimbursement_Form.pdf"
    r = analyze(client, path, "prebuilt-layout", mode, features=["keyValuePairs"])
    print(r.content)
    for table in r.tables or []:
        for cell in table.cells:
            print(cell.row_index, cell.column_index, cell.content)
    for page in r.pages:
        for mark in page.selection_marks or []:
            print("Mark:", mark.state, mark.confidence)
    for pair in r.key_value_pairs or []:
        print(pair.key.content if pair.key else "?",
              "=>", pair.value.content if pair.value else "?", pair.confidence)

def ask():
    records = json.loads(INDEX.read_text(encoding="utf-8"))
    leave = next(r for r in records if r["source"] == "Leave_Policy.pdf")
    question = "Can I carry all 24 unused annual leave days forward? Cite the rule."
    with chat.connect() as client:
        items = [{"role": "user", "content": leave["text"] + "\n" + question}]
        print(chat.ask(client, items).output_text)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "policies", "table", "invoice", "claim", "ask"])
    mode = parser.parse_args().mode
    if mode == "prepare":
        return prepare()
    if mode == "ask":
        return ask()
    with DocumentIntelligenceClient(os.environ["DI_ENDPOINT"], AzureCliCredential(),
                                    api_version="2024-11-30") as client:
        if mode == "policies":
            policies(client)
        elif mode == "invoice":
            invoice(client)
        else:
            inspect_form(client, mode)

if __name__ == "__main__":
    main()
```

</details>


```cmd
python src\extract.py prepare
```

Open `data/expenses/Hotel_Table.pdf`. This eighth sample adds a line-item table and an empty checkbox.

1. In the [Azure portal](https://portal.azure.com), create **Document Intelligence** in `rg-hr-ai-lab`. Choose a unique resource name and **Free F0** if available. Review pricing before selecting a paid tier.
2. Verify **Cognitive Services User** access on this resource. Under **Keys and Endpoint**, copy the resource-specific endpoint. Leave the keys private.
3. In [Document Intelligence Studio](https://formrecognizer.appliedai.azure.com), select your subscription, resource group and resource using Microsoft Entra authentication.
4. Run **Layout** on `Leave_Policy.pdf`. Then analyse `Hotel_Table.pdf` with both **Layout** and **Invoice**. Compare table cells with named invoice fields.

### Extract and validate

Replace `YOUR-DOC-RESOURCE` with the name from the Document Intelligence endpoint. Run each command separately.

```cmd
set "DI_ENDPOINT=https://YOUR-DOC-RESOURCE.cognitiveservices.azure.com/"
python src\extract.py policies
python src\extract.py table
python src\extract.py invoice
python src\extract.py claim
```

| Command | Inspect | Check |
|---|---|---|
| `policies` | `output/policies.json` | Five records, ten policy IDs and no expense records |
| `table` | `output/table.json` | Look for two room nights at INR 3,000 each. Check whether Layout recognised the box. |
| `invoice` | `output/invoice.json` | INV-101 and INR 6,600 including INR 600 tax |
| `claim` | `output/claim.json` | CLM-101 references INV-101. The claimant did not supply written approval. |

> [!NOTE]
> A field may be missing or uncertain. The lab uses 0.90 as an example confidence threshold for invoice ID and total. Investigate a `REVIEW` result against the original PDF. A field check never approves an expense.

### Answer the opening question

After `policies` reports `Exported 5 policies`, run the following command.

```cmd
python src\extract.py ask
```

> **Expected answer**  
> No. Contoso allows employees to carry forward up to **10 unused annual leave days** under **LEV-03**.

Compare this with `follow` in Lab 2. Python now selects `Leave_Policy.pdf` by filename and supplies its full text. Day 2 will replace that fixed choice with search.

## Day 2 handoff

- [ ] Confirm the final answer against page 1 of `Leave_Policy.pdf`.
- [ ] Keep `output/policies.json`, the source PDFs and all three programs in your local workspace.
- [ ] Check that the export excludes invoice and claim data.

Keep shared resources intact. If you created personal resources, review costs and follow your lab retention plan. Delete only resources you own and no longer need.

## Troubleshooting

| Symptom | First check |
|---|---|
| New CMD session | Return to the project root, activate `.venv` and repeat the three `set` commands. |
| Missing module | Run `python -m pip check` in the activated environment. Verify both scripts are in `src`. |
| 401 or 403 | Run `az login`. Confirm the tenant, service endpoint, assigned role and network access. |
| 404 | Check the deployment name and the Azure OpenAI v1 URL. Use the separate Document Intelligence endpoint for PDFs. |
| 429 | Pause before retrying. Check the deployment or service quota. |
| Missing PDF or JSON | Run the matching preparation command. Rerun `policies` successfully before `ask`. |
| Unexpected extraction | Compare the raw JSON with the source PDF. Inspect the field and currency before continuing. |

**Microsoft Learn** · [Foundry projects](https://learn.microsoft.com/azure/foundry/how-to/create-projects) · [Deploy a model](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/deploy-foundry-models) · [Responses API](https://learn.microsoft.com/azure/foundry/openai/how-to/responses) · [Document Intelligence Studio](https://learn.microsoft.com/azure/ai-services/document-intelligence/quickstarts/get-started-studio) · [Invoice model](https://learn.microsoft.com/azure/ai-services/document-intelligence/prebuilt/invoice)
