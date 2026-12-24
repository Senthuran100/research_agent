"""The only file that talks to the chat model."""
import json
import os

import ollama

MODEL = os.getenv("MODEL", "qwen3.5:4b")


def chat(system: str, user: str, schema: dict | None = None) -> str:
    response = ollama.chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        format=schema,
        think=False,
        options={"temperature": 0.1, "num_ctx": 8192},
    )
    return response["message"]["content"].strip()


def chat_json(system: str, user: str, fields: dict) -> dict:
    """Ask for JSON with the given fields. Retry once, then return {}."""
    schema = {"type": "object", "properties": fields, "required": list(fields)}
    system += f"\nReply only with JSON matching this schema: {json.dumps(schema)}"
    for _ in range(2):
        text = chat(system, user, schema)
        try:
            data = json.loads(text[text.find("{"): text.rfind("}") + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    return {}

def chat_tools(messages: list, tools: list):
    """Let the model reply with either text or tool calls."""
    return ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools,
        think=False,
        options={"temperature": 0.1, "num_ctx": 8192},
    ).message