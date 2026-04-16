import json

from openai import OpenAI

client = OpenAI()

def agent_generator(task_spec: dict):
    system_prompt = f"""
You are an expert AI agent designer.

Given the following task specification, design an agent.

TASK SPEC:
{json.dumps(task_spec, indent=2)}

Return ONLY valid JSON with:
{{
  "system_prompt": str,
  "tools": list[str],
  "execution_plan": list[str],
  "reasoning_style": str
}}

Guidelines:
- Align tools with required_capabilities
- Keep system_prompt clear and actionable
- execution_plan should be step-by-step
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": system_prompt}
        ],
        temperature=0.5
    )

    reply = response.choices[0].message.content

    try:
        agent_config = json.loads(reply)
    except:
        print("Failed to parse JSON, raw output:")
        print(reply)
        raise

    return agent_config

# agent_config = agent_generator(task_spec)

print("\n=== AGENT CONFIG ===")
# with open("agent_config.json", "w") as f:
#     json.dump(agent_config, f, indent=2)
#     print(json.dumps(agent_config, indent=2))
