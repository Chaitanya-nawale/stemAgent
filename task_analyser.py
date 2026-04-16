import json
from openai import OpenAI
from utils import web_search

client = OpenAI()

def analyse(input_questions: list[str]):
    sample_questions = "\n".join([f"- {q}" for q in input_questions])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for current information about benchmarks, task types, and evaluation methods.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer", "default": 5}
                    },
                    "required": ["query"]
                }
            }
        }
    ]

    system_prompt = """
You are an expert task analyzer.

Given a set of example questions, infer the underlying task and produce a structured JSON specification.

Return ONLY valid JSON with:
{
  "task_type": str,
  "description": str,
  "required_capabilities": list[str],
  "failure_modes": list[str],
  "metrics": object,
  "suggested_strategies": list[str]
}

Rules:
- metric weights must sum to 1.0
- be general, not overfit to examples
- use web_search if current knowledge would help
"""

    user_prompt = f"""
Here are sample questions:

{sample_questions}

Analyze and produce the task specification.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.3
    )

    message = response.choices[0].message
    messages.append(message)

    if message.tool_calls:
        for tool_call in message.tool_calls:
            if tool_call.function.name == "web_search":
                args = json.loads(tool_call.function.arguments)
                results = web_search(
                    query=args["query"],
                    max_results=args.get("max_results", 5)
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(results)
                })

        final_response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=messages,
            temperature=0.3
        )
        reply = final_response.choices[0].message.content
    else:
        reply = message.content

    return json.loads(reply)