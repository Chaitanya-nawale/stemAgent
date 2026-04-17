from openai import OpenAI
import json
import dataset as ds
import task_analyser as ta
import agent_config_generator as ag_config
import evaluation as ev
import statistics
import utils
import optimizer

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




agent = optimizer.build_agent_with_tools(agent_config, client)

print("Evaluating test split...")
test_results = []

for i, example in enumerate(splits['test']):
    print(f"Processing {i + 1}/{len(splits['test'])}: {example['sample_id']}")
    result = utils.run_single_example(example, agent)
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

