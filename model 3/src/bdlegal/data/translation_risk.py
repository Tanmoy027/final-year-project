import json
import os
import re
from pathlib import Path

def compute_risk(rec: dict) -> float:
    # Dummy implementation for structure
    # Real logic would use embeddings for xling_sim
    risk = 0.0
    
    en_digits = set(re.findall(r'\d+', rec.get('content_en', '')))
    bn_digits = set(re.findall(r'\d+', rec.get('content_bn', '')))
    # Basic mismatch check
    if len(en_digits.symmetric_difference(bn_digits)) > 0:
        risk += 0.3
        
    return min(1.0, risk)

def process_translation_risk(input_path: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            rec = json.loads(line)
            risk = compute_risk(rec)
            rec['translation_risk'] = risk
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')

if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    in_path = project_root / 'data' / 'processed' / 'records.jsonl'
    out_path = project_root / 'data' / 'processed' / 'translation_risk.jsonl'
    process_translation_risk(str(in_path), str(out_path))
