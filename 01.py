## API call to gpt-4.1-mini model

from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
import os

load_dotenv()

endpoint = "https://ajitfoundry4000.services.ai.azure.com/openai/v1"
deployment_name = "gpt-4.1-mini"

client = OpenAI(
    base_url=endpoint,
    api_key=os.getenv("API_KEY")
)

response = client.responses.create(
    model=deployment_name,
    input="What is the capital of France?",
)

print(response.output_text)
