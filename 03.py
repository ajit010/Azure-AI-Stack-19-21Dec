## Creating a Conversational Chatbot

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")+"/openai/v1/",
    api_key=os.environ["AZURE_OPENAI_API_KEY"]
)


messages=[
    {
        "role": "system",
        "content": "You are a helpful Azure IT Support assistant."

    }

]

while True:
    question = input("\nUser: ")

    if question.lower() == "exit":
        break

    messages.append({
        "role": "user",
        "content": question
    })


    response = client.chat.completions.create(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        messages=messages,
        max_completion_tokens=1000
    )

    answer = response.choices[0].message.content

    messages.append({
        "role": "assistant",
        "content": answer
    })

    print("AI: ", answer)