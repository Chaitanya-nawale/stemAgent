from ddgs import DDGS
import evaluation as ev

def web_search(query: str, max_results: int = 5):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", "")
            })
    return results

def run_single_example(example, agent):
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