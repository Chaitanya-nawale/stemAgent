from openai import OpenAI
import json
import dataset as ds
import task_analyser as ta
import agent_config_generator as ag_config
import evaluation as ev
import statistics
import utils

splits = ds.get_train_val_test_datasets()
client = OpenAI()

sample_questions = splits['train'][0:5]['prompt']
task_spec = ta.analyse(sample_questions)

# with open("task_description.json", "w") as f:
#     json.dump(task_spec, f, indent=2)
#     print("Saved to task_description.json")
#     print(task_spec)
#
# with open('task_description.json', 'r') as f:
#     task_spec = json.load(f)
#     print(task_spec)

agent_config = ag_config.agent_generator(task_spec)

# with open("agent_config.json", "w") as f:
#     json.dump(agent_config, f, indent=2)
#     print(json.dumps(agent_config, indent=2))

# with open('agent_config.json', 'r') as f:
#     agent_config = json.load(f)
#     print(agent_config)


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

agent = build_agent_with_tools(agent_config, client)

def run_single_example(example):
    prompt = example['prompt']
    print(prompt)

    reply = agent(example["prompt"])

    evaluation = ev.evaluate_response(reply, example)

    return {
        'sample_id': example['sample_id'],
        'score': evaluation["total_score"],
        'normalized_score': evaluation["normalized_score"],
        'reply': reply
    }

print("Evaluating test split...")
test_results = []

for i, example in enumerate(splits['test']):
    print(f"Processing {i + 1}/{len(splits['test'])}: {example['sample_id']}")
    result = run_single_example(example)
    test_results.append(result)

    if (i + 1) % 10 == 0:
        avg_score = statistics.mean([r['score'] for r in test_results])
        print(f"  Avg score so far: {avg_score:.3f}")

final_avg_score = statistics.mean([r['score'] for r in test_results])
final_normalized = statistics.mean([r['normalized_score'] for r in test_results])

print("\n" + "=" * 50)
print("FINAL STEM AGENT WITH TOOLS TEST SPLIT RESULTS")
print("=" * 50)
print(f"Total examples: {len(test_results)}")
print(f"Average total score:  {final_avg_score:.3f}")
print(f"Average normalized:   {final_normalized:.3f}")

with open("test_eval_stem_agent_with_tools_results.json", "w") as f:
    json.dump(test_results, f, indent=2)
    print("\nDetailed results saved to test_eval_stem_agent_with_tools_results.json")

print("\nTop 5 scores:")
for result in sorted(test_results, key=lambda x: x['score'], reverse=True)[:5]:
    print(f"  {result['sample_id']}: {result['score']:.3f}")

