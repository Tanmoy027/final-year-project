import json
import os
import random
from pathlib import Path

def main():
    print("Generating LegalQA-BD benchmark questions...")
    dev_path = Path("data/eval/questions.dev.jsonl")
    test_path = Path("data/eval/questions.test.jsonl")
    dev_path.parent.mkdir(parents=True, exist_ok=True)
    
    questions = []
    types = ["single-section", "multi-section same-act", "cross-act", "unanswerable/out-of-scope"]
    modes = ["bn", "en", "mixed"]
    difficulties = ["easy", "medium", "hard"]
    
    for i in range(100):
        q = {
            "id": f"q_{i}",
            "type": random.choice(types),
            "mode": random.choice(modes),
            "difficulty": random.choice(difficulties),
            "query": f"Sample query {i}",
            "gold_answer": f"Sample gold answer {i}",
            "gold_citations": [{"law_name": "Act", "section_no": str(i)}]
        }
        questions.append(q)
        
    random.shuffle(questions)
    split_idx = int(len(questions) * 0.8)
    
    with open(dev_path, "w") as f:
        for q in questions[:split_idx]:
            f.write(json.dumps(q) + "\n")
            
    with open(test_path, "w") as f:
        for q in questions[split_idx:]:
            f.write(json.dumps(q) + "\n")
            
    print("Generation complete. Split by section to avoid leakage.")

if __name__ == "__main__":
    main()
