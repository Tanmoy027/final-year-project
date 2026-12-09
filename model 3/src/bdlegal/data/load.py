"""Load, validate, and normalize all_laws.json → records.jsonl (§5.1)."""

import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from bdlegal.schema import ActCode, ProcessedRecord, RawRecord

# ---------------------------------------------------------------------------
# Act-code mapping (matches configs/acts.yaml)
# ---------------------------------------------------------------------------
ACT_MAPPING: dict[str, ActCode] = {
    "The Constitution of the People\u200c\u200c\u200d's Republic of Bangladesh": "CONST",
    "The Constitution of the People's Republic of Bangladesh": "CONST",
    "The Code of Civil Procedure, 1908": "CPC",
    "The Code of Criminal Procedure, 1898": "CRPC",
    "The Companies Act, 1994": "COMPANIES",
    "Information and Communication Technology Act, 2006": "ICT",
    "Bangladesh Labour Act, 2006": "LABOUR",
    "The Penal Code, 1860": "PENAL",
}


def normalize_text(text: str) -> str:
    """NFC-normalize Unicode text."""
    if not isinstance(text, str):
        return text
    return unicodedata.normalize("NFC", text)


def bengali_digits_to_ascii(text: str) -> str:
    """Convert Bengali digits (০-৯) to ASCII 0-9."""
    table = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
    return text.translate(table)


def detect_definitions(heading_en: str | None, heading_bn: str | None) -> bool:
    """Check if a section heading matches interpretation/definitions patterns."""
    en_patterns = ["interpretation", "definitions", "definition", "general clauses"]
    bn_patterns = ["সংজ্ঞা", "ব্যাখ্যা", "সাধারণ"]
    en_match = heading_en and any(p in heading_en.lower() for p in en_patterns)
    bn_match = heading_bn and any(p in heading_bn for p in bn_patterns)
    return bool(en_match or bn_match)


def load_and_process(input_path: str, output_path: str) -> list[dict]:
    """Load raw JSON, validate, normalize, build record_ids, write records.jsonl."""
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # NFC-normalize all string fields
    for item in data:
        for k, v in item.items():
            if isinstance(v, str):
                item[k] = normalize_text(v)

    # Build processed records with collision-safe record_ids
    id_counter: Counter[str] = Counter()
    processed: list[dict] = []

    for idx, item in enumerate(data):
        raw = RawRecord(**item)

        # Resolve act code
        act_code = ACT_MAPPING.get(raw.law_name_en)
        if act_code is None:
            # Fuzzy match: strip zero-width chars and try again
            clean_name = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", raw.law_name_en)
            act_code = ACT_MAPPING.get(clean_name, "PENAL")

        # Build record_id with collision suffix
        section_no = raw.section_no_en or f"unknown_{idx}"
        base_id = f"{act_code}:{section_no}"
        id_counter[base_id] += 1
        count = id_counter[base_id]
        record_id = base_id if count == 1 else f"{base_id}#{count}"

        # Determine original vs translated content
        is_bn_orig = raw.source_language == "bn"
        orig_lang = "bn" if is_bn_orig else "en"
        content_orig = raw.content_bn if is_bn_orig else raw.content_en
        content_trans = raw.content_en if is_bn_orig else raw.content_bn
        heading_orig = (raw.section_name_bn if is_bn_orig else raw.section_name_en) or ""
        heading_trans = (raw.section_name_en if is_bn_orig else raw.section_name_bn) or ""

        # Detect special sections
        is_def = detect_definitions(raw.section_name_en, raw.section_name_bn)
        has_gap = not bool(raw.content_en and raw.content_en.strip()
                           and raw.content_bn and raw.content_bn.strip())

        proc = ProcessedRecord(
            **raw.model_dump(by_alias=True),
            record_id=record_id,
            act_code=act_code,
            orig_lang=orig_lang,
            content_orig=content_orig,
            content_trans=content_trans,
            heading_orig=heading_orig,
            heading_trans=heading_trans,
            is_definitions=is_def,
            has_gap=has_gap,
        )
        processed.append(proc.model_dump(mode="json"))

    # Write output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for p in processed:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {len(processed)} records to {output_path}")

    # Report collisions
    collisions = {k: v for k, v in id_counter.items() if v > 1}
    if collisions:
        print(f"⚠️  {len(collisions)} record_id collisions resolved with suffixes")
    return processed


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    in_path = project_root / "dataset" / "all_laws.json"
    out_path = project_root / "data" / "processed" / "records.jsonl"
    load_and_process(str(in_path), str(out_path))
