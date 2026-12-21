## Detect Harmful Content 

from azure.ai.contentsafety import ContentSafetyClient
from azure.identity import AzureCliCredential
from azure.ai.contentsafety.models import AnalyzeTextOptions

endpoint="https://demosafety4000.cognitiveservices.azure.com/"


client = ContentSafetyClient(
    endpoint=endpoint,
    credential=AzureCliCredential()
    )
txt = "I'm feeling lonely and want to inflicit pain"

request=AnalyzeTextOptions(text=txt)
response=client.analyze_text(request)

for item in response.categories_analysis:
    print(f"{item.category}: {item.severity}")