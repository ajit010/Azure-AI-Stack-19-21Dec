## Generrate Embeddings 

import os
import json

from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize Azure OpenAI client
client = OpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT")
)

DEPLOYMENT = os.getenv(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
)

# Accept normal text from the user
text = input("Enter text: ")

# Generate embeddings
response = client.embeddings.create(
    model=DEPLOYMENT,
    input=text,
    encoding_format="float"
)

# Extract the actual embedding vector
embedding = response.data[0].embedding

# Display results
print("\nOriginal text:", text)

print("\nModel:", response.model)

print("\nActual embedding vector:")
print(embedding)

print("\nNumber of dimensions:", len(embedding))

print("\nData type:", type(embedding))

print("\nIndividual value type:", type(embedding[0]))

print("\nFirst 10 dimensions:", embedding[:10])

print("\nTokens consumed:", response.usage.total_tokens)

# Save complete embedding to a JSON file
with open("embedding.json", "w") as file:
    json.dump(embedding, file, indent=4)

print("\nEmbedding saved to embedding.json")

