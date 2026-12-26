"""Run the test questions and score the answers."""
import csv
import json
import os
import time

import ollama

from llm import MODEL
from main import run

# Keep the judge the same while you compare models
JUDGE = os.getenv("JUDGE_MODEL", "qwen3.5:4b")
SCHEMA = {"type": "object", "properties": {"correct": {"type": "boolean"}},
          "required": ["correct"]}


def judge(question: str, expected: str, answer: str) -> bool:
    prompt = (f"Question: {question}\nExpected answer: {expected}\nActual answer: {answer}\n"
              "Does the actual answer agree with the expected answer? Reply in JSON.")
    reply = ollama.chat(model=JUDGE, messages=[{"role": "user", "content": prompt}],
                        format=SCHEMA, think=False, options={"temperature": 0})
    try:
        return json.loads(reply.message.content)["correct"] is True
    except (json.JSONDecodeError, KeyError, TypeError):
        return False


with open("questions.json") as f:
    cases = json.load(f)

rows = []
for case in cases:
    print(f"\n{case['question']}")
    start = time.time()
    state = run(case["question"])
    seconds = round(time.time() - start, 1)
    rows.append({**case, "answer": state.draft, "approved": state.approved,
                 "correct": judge(case["question"], case["expected"], state.draft),
                 "seconds": seconds})

output = f"results_{MODEL.replace(':', '_')}.csv"
with open(output, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nModel: {MODEL}")
print(f"Correct: {sum(r['correct'] for r in rows)}/{len(rows)}")
print(f"Approved: {sum(r['approved'] for r in rows)}/{len(rows)}")
print(f"Average time: {sum(r['seconds'] for r in rows) / len(rows):.1f}s")
print(f"Details saved to {output}")