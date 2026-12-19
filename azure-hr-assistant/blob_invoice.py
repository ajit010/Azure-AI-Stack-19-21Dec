## Analyze the Remotely Stored Document by Doc Intelligence

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from azure.storage.blob import BlobClient

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
load_dotenv()


## Document Intelligence Client
client = DocumentIntelligenceClient(
    endpoint=os.environ["DOCUMENT_INTELLIGENCE_ENDPOINT"],
    credential=AzureKeyCredential(
        os.environ["DOCUMENT_INTELLIGENCE_KEY"]
    )
)


## Connect to Private Blob 

blob_client = BlobClient.from_connection_string(
    conn_str=os.environ["AZURE_STORAGE_CONNECTION_STRING"],
    container_name=os.environ["AZURE_STORAGE_CONTAINER"],
    blob_name="Sample_Invoice.pdf"

)

## Download PDF into memory

pdf_data= blob_client.download_blob().readall()


## Send PDF Bytes to Document Intelligence

poller = client.begin_analyze_document(
        "prebuilt-invoice",
        body=pdf_data,
        content_type="application/octet-stream"
    )

result = poller.result()

## Print Out Extracted Invoice Fields

for document in result.documents:
    for name, field in document.fields.items():
        print(f"{name}: {field.content}")