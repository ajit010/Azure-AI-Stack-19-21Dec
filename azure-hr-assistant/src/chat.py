import argparse
import json

from openai import OpenAI, APIError

from azure.identity import (
    AzureCliCredential,
    get_bearer_token_provider
)

from azure.core.exceptions import ClientAuthenticationError


# ==================================================
# 1. AZURE CONFIGURATION
# ==================================================

RESOURCE = "replace-me"

DEPLOYMENT = "hr-chat"


# ==================================================
# 2. QUESTION AND BUSINESS INFORMATION
# ==================================================

QUESTION = (
    "How many annual leave days does Contoso "
    "give me each year?"
)

RULES = (
    "You are Contoso's HR assistant. "
    "Use only supplied policy evidence or tool results. "
    "Cite the policy ID. "
    "If evidence is missing, say you cannot confirm. "
    "Never guess or approve requests."
)

POLICY = (
    "LEV-01 | Employees receive 24 annual leave "
    "days per calendar year."
)


# ==================================================
# 3. STRUCTURED OUTPUT SCHEMA
# ==================================================

FORMAT = {
    "type": "json_schema",
    "name": "leave_answer",
    "strict": True,

    "schema": {
        "type": "object",

        "properties": {
            "days": {
                "type": ["integer", "null"]
            },

            "source": {
                "type": ["string", "null"]
            }
        },

        "required": ["days", "source"],

        "additionalProperties": False
    }
}


# ==================================================
# 4. FUNCTION CALLING DEFINITION
# ==================================================

TOOL = {
    "type": "function",

    "name": "get_annual_leave_policy",

    "description": "Read Contoso's annual leave policy.",

    "strict": True,

    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False
    }
}


def get_annual_leave_policy():
    return POLICY


# ==================================================
# 5. COMMON MODEL INVOCATION FUNCTION
# ==================================================

def ask(client, items, **options):

    r = client.responses.create(
        model=DEPLOYMENT,

        instructions=RULES,

        input=items,

        store=False,

        max_output_tokens=1200,

        **options
    )

    # Display token consumption

    if r.usage:
        print(
            "Tokens in/out:",
            r.usage.input_tokens,
            r.usage.output_tokens
        )

    # Detect incomplete model responses

    if r.status != "completed":
        raise ValueError(
            f"{r.status}: "
            f"{r.incomplete_details or r.error}"
        )

    # A response may contain text or a tool request

    if not r.output_text and not any(
        i.type == "function_call"
        for i in r.output
    ):
        raise ValueError(
            "No answer. Check for a refusal "
            "or filtered output."
        )

    return r


# ==================================================
# 6. APPLICATION WORKFLOW
# ==================================================

def run(client, mode):

    items = [
        {
            "role": "user",
            "content": QUESTION
        }
    ]


    # ----------------------------------------------
    # Add organizational knowledge
    # ----------------------------------------------

    if mode in ("grounded", "follow", "json"):

        items[0]["content"] = (
            POLICY + "\n" + QUESTION
        )


    # ----------------------------------------------
    # Structured JSON output
    # ----------------------------------------------

    if mode == "json":

        r = ask(
            client,
            items,
            text={"format": FORMAT}
        )

        data = json.loads(r.output_text)

        print(data)

        expected = {
            "days": 24,
            "source": "LEV-01"
        }

        if data != expected:
            raise ValueError(
                "Answer failed the known policy test."
            )

        print("PASS: policy matches")

        return


    # ----------------------------------------------
    # Function calling workflow
    # ----------------------------------------------

    if mode == "tool":

        r = ask(
            client,
            items,
            tools=[TOOL],
            tool_choice="required",
            parallel_tool_calls=False
        )

        calls = [
            i for i in r.output
            if i.type == "function_call"
        ]

        # Validate the requested tool

        if (
            len(calls) != 1
            or calls[0].name != TOOL["name"]
        ):
            raise ValueError(
                "Unexpected tool request"
            )

        call = calls[0]

        # Validate input arguments

        if json.loads(call.arguments) != {}:
            raise ValueError(
                "Unexpected arguments"
            )

        print("Python executing:", call.name)

        # Preserve the model's tool request

        items.extend(r.output)

        # Execute the approved Python function

        items.append({
            "type": "function_call_output",
            "call_id": call.call_id,
            "output": get_annual_leave_policy()
        })


    # ----------------------------------------------
    # Generate the final answer
    # ----------------------------------------------

    answer = ask(client, items).output_text

    print(answer)


    # ----------------------------------------------
    # Follow-up conversation
    # ----------------------------------------------

    if mode == "follow":

        items.append({
            "role": "assistant",
            "content": answer
        })

        items.append({
            "role": "user",
            "content": "Can I carry all of them forward?"
        })

        print(
            ask(client, items).output_text
        )


# ==================================================
# 7. PROGRAM ENTRY POINT
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "baseline",
            "grounded",
            "follow",
            "json",
            "tool"
        ]
    )

    mode = parser.parse_args().mode

    if RESOURCE == "replace-me":

        parser.error(
            "Set RESOURCE to your Foundry resource name."
        )

    # Authenticate using Azure CLI identity

    token = get_bearer_token_provider(
        AzureCliCredential(),
        "https://ai.azure.com/.default"
    )

    try:

        with OpenAI(
            api_key=token,

            timeout=45,

            max_retries=2,

            base_url=(
                f"https://{RESOURCE}"
                ".openai.azure.com/openai/v1/"
            )
        ) as client:

            run(client, mode)

    except (
        APIError,
        ClientAuthenticationError,
        ValueError
    ) as e:

        raise SystemExit(
            f"{type(e).__name__}: {e}"
        )





