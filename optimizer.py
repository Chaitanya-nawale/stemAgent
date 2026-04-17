import json
from collections import Counter
import statistics
import evaluation as ev
import utils

def build_agent_without_tools(agent_config, client, model="gpt-4.1-mini"):
    system_prompt = agent_config["system_prompt"]
    execution_plan = "\n".join(
        [f"{i + 1}. {step}" for i, step in enumerate(agent_config["execution_plan"])]
    )
    reasoning_style = agent_config.get("reasoning_style", "")

    full_system_prompt = f"""
{system_prompt}

--- EXECUTION PLAN ---
{execution_plan}

--- REASONING STYLE ---
{reasoning_style}

Instructions:
- Follow the execution plan carefully
- Think step-by-step internally
- Produce a structured, high-quality final answer
"""

    def agent_fn(user_query):
        messages = [
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": user_query}
        ]

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.5
        )

        return response.choices[0].message.content

    return agent_fn

def refine_agent_config(agent_config, failures, client):
    if not failures:
        return agent_config

    formatted_failures = []
    for f in failures[:5]:
        if isinstance(f, dict):
            formatted_failures.append(f)
        else:
            parts = f.split("|")
            formatted_failures.append({
                "criterion": parts[0].strip(),
                "reason": parts[1].strip() if len(parts) > 1 else ""
            })

    prompt = f"""
You are improving an AI agent.

CURRENT AGENT CONFIG:
{json.dumps(agent_config, indent=2)}

OBSERVED FAILURES:
{json.dumps(formatted_failures, indent=2)}

Your job:
- Fix these failures explicitly
- Update system_prompt to enforce better structure and completeness
- Update execution_plan with missing steps
- Keep improvements minimal but effective

Focus on:
- covering all parts of the question
- structured output (sections, clarity)
- reasoning completeness

Return ONLY valid JSON.
NO explanation.
"""

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    raw = response.choices[0].message.content

    import re

    def extract_json(text):
        try:
            return json.loads(text)
        except:
            pass

        match = re.search(r"```json(.*?)```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except:
                pass

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except:
                pass

        return None

    parsed = extract_json(raw)

    if parsed is None:
        print("Refinement failed. Raw output:\n", raw[:500])
        return agent_config

    print("Refinement successful")

    return parsed

def build_agent_with_tools(agent_config, client, model="gpt-4.1-mini"):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web for relevant and up-to-date information to help answer the user's query.",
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
    system_prompt = agent_config["system_prompt"]
    execution_plan = "\n".join(
        [f"{i + 1}. {step}" for i, step in enumerate(agent_config["execution_plan"])]
    )
    reasoning_style = agent_config.get("reasoning_style", "")

    full_system_prompt = f"""
{system_prompt}

--- EXECUTION PLAN ---
{execution_plan}

--- REASONING STYLE ---
{reasoning_style}

Instructions:
- Follow the execution plan carefully
- Think step-by-step internally
- Produce a structured, high-quality final answer
"""

    def agent_fn(user_query):
        messages = [
            {"role": "system", "content": full_system_prompt},
            {"role": "user", "content": user_query}
        ]

        for _ in range(3):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.3
            )

            message = response.choices[0].message
            messages.append(message)

            if not message.tool_calls:
                return message.content or ""

            for tool_call in message.tool_calls:
                if tool_call.function.name == "web_search":
                    try:
                        args = json.loads(tool_call.function.arguments)
                    except:
                        args = {"query": user_query}

                    results = utils.web_search(
                        query=args.get("query", user_query),
                        max_results=args.get("max_results", 5)
                    )

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(results)
                    })

        return message.content if message else ""

    return agent_fn

def evolve_agent(agent_config, splits, client, iterations=5, sample_size=5):
    best_score = -1
    best_config = agent_config
    patience = 2
    no_improve = 0

    for iteration in range(iterations):
        print(f"\n=== ITERATION {iteration} ===")

        agent = build_agent_without_tools(agent_config, client)

        scores = []
        all_failures = []
        dataset_slice = splits['train'].select(range(sample_size))

        for example in dataset_slice:
            print("starting example")
            reply = agent(example["prompt"])
            evaluation = ev.evaluate_response(reply, example)

            scores.append(evaluation["normalized_score"])

            failures = ev.extract_failures_from_details(evaluation)
            all_failures.extend(failures)

        avg_score = statistics.mean(scores)
        print(f"Score: {avg_score:.4f}")

        if avg_score > best_score:
            best_score = avg_score
            best_config = agent_config
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            print("Stopping: no improvement")
            break

        failure_counts = Counter(all_failures)
        top_failures = [f for f, _ in failure_counts.most_common(10)]

        agent_config = refine_agent_config(agent_config, top_failures, client)

    return best_config, best_score