import argparse
import json
import os
from pathlib import Path
from azure.identity import AzureCliCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
import chat
from dotenv import load_dotenv

load_dotenv()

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
    with DocumentIntelligenceClient(os.environ["DOCUMENT_INTELLIGENCE_ENDPOINT"], AzureCliCredential(),
                                    api_version="2024-11-30") as client:
        if mode == "policies":
            policies(client)
        elif mode == "invoice":
            invoice(client)
        else:
            inspect_form(client, mode)

if __name__ == "__main__":
    main()