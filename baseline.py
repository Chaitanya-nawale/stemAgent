from openai import OpenAI
import json
import dataset as ds
import evaluation as ev
import statistics

splits = ds.get_train_val_test_datasets()
client = OpenAI()

def run_single_example(example):
    prompt = example['prompt']
    print(prompt)

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]

    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=messages,
        temperature=0.2
    )

    reply = response.choices[0].message.content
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
        print(f" Avg score so far: {avg_score:.3f}")

final_avg_score = statistics.mean([r['score'] for r in test_results])
final_normalized = statistics.mean([r['normalized_score'] for r in test_results])

print("\n" + "=" * 50)
print("FINAL TEST SPLIT RESULTS")
print("=" * 50)
print(f"Total examples: {len(test_results)}")
print(f"Average total score:  {final_avg_score:.3f}")
print(f"Average normalized:   {final_normalized:.3f}")

with open("test_eval_results.json", "w") as f:
    json.dump(test_results, f, indent=2)

print("\nDetailed results saved to train_eval_results.json")

print("\nTop 5 scores:")
for result in sorted(test_results, key=lambda x: x['score'], reverse=True)[:5]:
    print(f"  {result['sample_id']}: {result['score']:.3f}")
