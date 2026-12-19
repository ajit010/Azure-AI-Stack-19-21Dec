import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
load_dotenv()

client = DocumentIntelligenceClient(
    endpoint=os.environ["DOCUMENT_INTELLIGENCE_ENDPOINT"],
    credential=AzureKeyCredential(
        os.environ["DOCUMENT_INTELLIGENCE_KEY"]
    )
)


## Upload local pdf tp docuemnt intelligence

invoice_path = Path(__file__).resolve().parent / "Sample_Invoice.pdf"
with invoice_path.open("rb") as file:
    poller = client.begin_analyze_document(
        "prebuilt-invoice",
        body=file,
        content_type="application/octet-stream"
    )

    result = poller.result()

## Print Out Extracted Invoice Fields

for document in result.documents:
    for name, field in document.fields.items():
        print(f"{name}: {field.content}")