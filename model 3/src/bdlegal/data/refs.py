import json
import os
import re
from pathlib import Path
from bdlegal.schema import EdgeRecord

def extract_references(input_path: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Regex patterns
    en_pattern = r'section\s*(\d+[A-Z]?)'
    bn_pattern = r'ধারা\s*(\d+)'
    
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            rec = json.loads(line)
            source_id = rec['record_id']
            act_code = rec['act_code']
            
            targets = []
            
            # Extract EN targets
            en_matches = re.finditer(en_pattern, rec.get('content_en', ''), re.IGNORECASE)
            for m in en_matches:
                target_sec = m.group(1)
                targets.append(f"{act_code}:{target_sec}")
                
            # Extract BN targets
            bn_matches = re.finditer(bn_pattern, rec.get('content_bn', ''))
            for m in bn_matches:
                target_sec = m.group(1)
                targets.append(f"{act_code}:{target_sec}")
                
            for target_id in set(targets):
                if target_id != source_id:
                    edge = EdgeRecord(
                        source_id=source_id,
                        target_id=target_id,
                        edge_type='REFERS_TO',
                        method='regex',
                        confidence=0.8
                    )
                    fout.write(json.dumps(edge.model_dump(), ensure_ascii=False) + '\n')

if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    in_path = project_root / 'data' / 'processed' / 'records.jsonl'
    out_path = project_root / 'data' / 'processed' / 'edges.jsonl'
    extract_references(str(in_path), str(out_path))
