import json
import re
import os
from pathlib import Path
from bdlegal.schema import ProcessedRecord, ChunkRecord

MAX_CHUNK_TOKENS = 512

def estimate_tokens(text: str) -> int:
    return len(text.split())

def build_contextual_header(record: dict, lang: str) -> str:
    parts = []
    if lang == 'en':
        if record.get('law_name_en'): parts.append(record['law_name_en'])
        if record.get('part_name_en'): parts.append(record['part_name_en'])
        if record.get('chapter_name_en'): parts.append(record['chapter_name_en'])
        sec = f"s.{record.get('section_no_en', '')} {record.get('section_name_en', '')}".strip()
        if sec: parts.append(sec)
    else:
        if record.get('law_name_bn'): parts.append(record['law_name_bn'])
        if record.get('part_name_bn'): parts.append(record['part_name_bn'])
        if record.get('chapter_name_bn'): parts.append(record['chapter_name_bn'])
        sec = f"ধারা {record.get('section_no_bn', '')} {record.get('section_name_bn', '')}".strip()
        if sec: parts.append(sec)
    return " › ".join(parts)

def chunk_text(text: str) -> list[str]:
    # Simplified splitting logic at (1), (2), (a) etc.
    if estimate_tokens(text) <= MAX_CHUNK_TOKENS:
        return [text]
    # Rough split by sub-sections
    pattern = r'(?=\(\d+\)|\([a-z]\))'
    parts = re.split(pattern, text)
    chunks = []
    curr = ""
    for p in parts:
        if estimate_tokens(curr + p) > MAX_CHUNK_TOKENS and curr:
            chunks.append(curr.strip())
            curr = p
        else:
            curr += p
    if curr:
        chunks.append(curr.strip())
    return chunks

def process_chunks(input_path: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            rec = json.loads(line)
            
            header_en = build_contextual_header(rec, 'en')
            header_bn = build_contextual_header(rec, 'bn')
            
            en_chunks = chunk_text(rec['content_en'])
            bn_chunks = chunk_text(rec['content_bn'])
            
            # Simple alignment for script
            max_len = max(len(en_chunks), len(bn_chunks))
            
            for i in range(max_len):
                text_en = en_chunks[i] if i < len(en_chunks) else ""
                text_bn = bn_chunks[i] if i < len(bn_chunks) else ""
                
                chunk = ChunkRecord(
                    record_id=rec['record_id'],
                    chunk_idx=i,
                    contextual_header_en=header_en,
                    contextual_header_bn=header_bn,
                    text_en=text_en,
                    text_bn=text_bn,
                    side_is_original_en=(rec['orig_lang'] == 'en'),
                    side_is_original_bn=(rec['orig_lang'] == 'bn')
                )
                fout.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + '\n')

if __name__ == '__main__':
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    in_path = project_root / 'data' / 'processed' / 'records.jsonl'
    out_path = project_root / 'data' / 'processed' / 'chunks.jsonl'
    process_chunks(str(in_path), str(out_path))
