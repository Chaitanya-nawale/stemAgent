import re
import json
from openai import OpenAI

client = OpenAI()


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

def extract_failures_from_details(evaluation):
    failures = []

    for item in evaluation.get("details", []):
        score = item.get("score", 0)
        criterion = item.get("criterion", "")
        reason = item.get("reason", "")

        if score < 0.5:
            failures.append(f"{criterion} | {reason}")

    return failures

def evaluate_response(response_text, sample, model="gpt-4.1-mini"):
    rubrics = sample["rubrics"]

    eval_prompt = f"""
You are an expert evaluator.

Evaluate the following response against multiple criteria.

Response:
\"\"\"
{response_text}
\"\"\"

Criteria:
{json.dumps(rubrics, indent=2)}

Return ONLY valid JSON:
{{
  "results": [
    {{
      "criterion": "...",
      "score": float (0 to 1),
      "reason": "short explanation"
    }}
  ]
}}

IMPORTANT:
- Output ONLY JSON
- No markdown
- No extra text
- Keep order SAME as input
"""

    res = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": eval_prompt}],
        temperature=0
    )

    raw_output = res.choices[0].message.content

    parsed = extract_json(raw_output)

    if parsed is None:
        print("Failed to parse JSON. Raw output:\n", raw_output)
        return {
            "total_score": 0,
            "max_score": 1,
            "normalized_score": 0,
            "details": []
        }

    # Safe scoring
    total_score = 0
    max_score = 0

    results = parsed.get("results", [])

    for i, rubric in enumerate(rubrics):
        weight = rubric["weight"]
        max_score += weight

        if i < len(results):
            score = results[i].get("score", 0)
        else:
            score = 0

        total_score += score * weight

    normalized_score = total_score / max_score if max_score != 0 else 0

    return {
        "total_score": total_score,
        "max_score": max_score,
        "normalized_score": normalized_score,
        "details": results
    }
