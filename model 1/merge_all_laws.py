"""
Merge Already-Translated Bilingual Law Files
------------------------------------------------
No translation happens here — this assumes every file in the input folder is
already fully bilingual. This version detects fields by ALIAS, not by exact
key name, so a file that still has old-style keys (e.g. "content" / "article_bn"
instead of "content_en" / "content_bn") gets picked up correctly instead of
silently producing null content for every record in that file.

Usage:
    python merge_all_laws.py
    python merge_all_laws.py --input-folder dataset --output-json merged/all_laws.json --output-csv merged/all_laws.csv
"""

import csv
import json
import re
import argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# EDIT THESE
# ---------------------------------------------------------------------------
DEFAULT_INPUT_FOLDER = "dataset"            # folder holding your translated per-law .json files
DEFAULT_OUTPUT_JSON = "merged/all_laws.json"
DEFAULT_OUTPUT_CSV = "merged/all_laws.csv"

# Which raw key names to check for each canonical field, in priority order.
# Extend this if you spot yet another key spelling in one of your 7 files.
FIELD_ALIASES = {
    "law_name": ["law_name_en", "law_name_bn", "law_name"],
    "part_no": ["part_no_en", "part_no_bn", "part_no", "part_number"],
    "part_name": ["part_name_en", "part_name_bn", "part_name"],
    "chapter_no": ["chapter_no_en", "chapter_no_bn", "chapter_no", "chapter_number"],
    "chapter_name": ["chapter_name_en", "chapter_name_bn", "chapter_name"],
    "section_no": ["section_no_en", "section_no_bn", "section_no", "section_number"],
    "section_name": ["section_name_en", "section_name_bn", "section_name",
                      "article_name_en", "article_name_bn"],
    "content": ["content_en", "content_bn", "content", "article_bn", "article_en"],
}
CANONICAL_FIELDS = list(FIELD_ALIASES.keys())

# Output column order: <field>_en, <field>_bn for every canonical field, then source_language
OUTPUT_FIELDS = [f"{field}_{lang}" for field in CANONICAL_FIELDS for lang in ("en", "bn")] + ["source_language"]
CSV_FIELDS = OUTPUT_FIELDS + ["_source_file"]

BANGLA_RE = re.compile(r"[\u0980-\u09FF]")


def clean(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def detect_lang(text: str) -> str:
    if not text:
        return "en"
    bn = len(BANGLA_RE.findall(text))
    return "bn" if bn > len(text) * 0.3 else "en"


def collect_field_values(row: dict, field: str):
    """Checks every known alias key name for this field, classifying whatever
    text is found by its ACTUAL detected script — not by the key's suffix,
    which is sometimes stale/wrong in older per-law files."""
    en_val, bn_val = "", ""
    for key in FIELD_ALIASES.get(field, [f"{field}_en", f"{field}_bn", field]):
        v = clean(row.get(key, ""))
        if not v:
            continue
        lang = detect_lang(v)
        if lang == "en" and not en_val:
            en_val = v
        elif lang == "bn" and not bn_val:
            bn_val = v
    return en_val, bn_val


def load_json_file(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def normalize_record(row: dict, source_file: str) -> dict:
    out = {}
    for field in CANONICAL_FIELDS:
        en_val, bn_val = collect_field_values(row, field)
        out[f"{field}_en"] = en_val or None
        out[f"{field}_bn"] = bn_val or None
    out["source_language"] = row.get("source_language") or detect_lang(
        out["content_bn"] or out["content_en"] or out["law_name_bn"] or out["law_name_en"] or ""
    )
    out["_source_file"] = row.get("_source_file", source_file)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-folder", default=DEFAULT_INPUT_FOLDER)
    ap.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    ap.add_argument("--output-csv", default=DEFAULT_OUTPUT_CSV)
    args = ap.parse_args()

    input_folder = Path(args.input_folder)
    json_files = sorted(input_folder.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found in {input_folder}")

    all_records = []
    per_law_counts = {}
    missing_content_count = 0
    missing_content_by_file = {}

    for f in json_files:
        records = load_json_file(f)
        file_missing = 0
        for r in records:
            normalized = normalize_record(r, f.name)
            all_records.append(normalized)
            law = normalized["law_name_en"] or normalized["law_name_bn"] or "(unknown law)"
            per_law_counts[law] = per_law_counts.get(law, 0) + 1
            if not normalized["content_en"] and not normalized["content_bn"]:
                missing_content_count += 1
                file_missing += 1
        if file_missing:
            missing_content_by_file[f.name] = file_missing
        print(f"[loaded] {f.name}: {len(records)} records"
              + (f"  [WARNING: {file_missing} with no content]" if file_missing else ""))

    out_json_path = Path(args.output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")

    out_csv_path = Path(args.output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in all_records:
            writer.writerow({k: ("" if v is None else v) for k, v in r.items()})

    print(f"\nMerged {len(all_records)} records from {len(json_files)} file(s).")
    print("Per-law breakdown:")
    for law, count in per_law_counts.items():
        print(f"  {law}: {count}")
    if missing_content_count:
        print(f"\n[WARNING] {missing_content_count} record(s) total have NO content in either language:")
        for fname, cnt in missing_content_by_file.items():
            print(f"    {fname}: {cnt} record(s) — check this file's field names")
    print(f"\nJSON: {out_json_path}")
    print(f"CSV:  {out_csv_path}")


if __name__ == "__main__":
    main()
