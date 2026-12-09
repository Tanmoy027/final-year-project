"""Generate data_report.md from records.jsonl (§5.1)."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path


def generate_report(input_path: str, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    records = []
    with open(input_path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # Counts per act
    act_counts = Counter(r.get("act_code", "UNKNOWN") for r in records)

    # Source language distribution per act
    lang_per_act = defaultdict(Counter)
    lang_total = Counter()
    for r in records:
        act = r.get("act_code", "UNKNOWN")
        lang = r.get("source_language", "UNKNOWN")
        lang_per_act[act][lang] += 1
        lang_total[lang] += 1

    # Null patterns per field per act
    null_fields = defaultdict(lambda: defaultdict(int))
    all_keys = set()
    for r in records:
        act = r.get("act_code", "UNKNOWN")
        for k, v in r.items():
            all_keys.add(k)
            if v is None:
                null_fields[act][k] += 1

    # Gap list
    gaps = [r["record_id"] for r in records if r.get("has_gap")]

    # Duplicate section numbers
    seen_ids = Counter(r["record_id"] for r in records)
    duplicates = {k: v for k, v in seen_ids.items() if v > 1}

    # Length statistics per act
    len_stats = defaultdict(list)
    for r in records:
        act = r.get("act_code", "UNKNOWN")
        en_len = len(r.get("content_en", ""))
        bn_len = len(r.get("content_bn", ""))
        len_stats[act].append((en_len, bn_len))

    # Definitions sections
    definitions = [r["record_id"] for r in records if r.get("is_definitions")]

    # Check for Schedules
    schedule_records = [
        r["record_id"]
        for r in records
        if any(
            kw in (r.get("section_name_en", "") or "").lower()
            for kw in ["schedule", "appendix"]
        )
        or any(
            kw in (r.get("part_name_en", "") or "").lower()
            for kw in ["schedule", "appendix"]
        )
    ]

    # Write report
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Data Report\n\n")
        f.write(f"**Total records:** {len(records)}\n\n")

        f.write("## Records per Act\n\n")
        f.write("| Act Code | Count |\n|----------|-------|\n")
        for act, cnt in sorted(act_counts.items()):
            f.write(f"| {act} | {cnt} |\n")

        f.write("\n## Source Language Distribution\n\n")
        f.write(f"**Overall:** {dict(lang_total)}\n\n")
        f.write("| Act | bn | en |\n|-----|-----|-----|\n")
        for act in sorted(lang_per_act.keys()):
            bn = lang_per_act[act].get("bn", 0)
            en = lang_per_act[act].get("en", 0)
            f.write(f"| {act} | {bn} | {en} |\n")

        f.write("\n## Null Patterns per Act\n\n")
        for act in sorted(null_fields.keys()):
            nulls = null_fields[act]
            if nulls:
                f.write(f"### {act}\n")
                for field, cnt in sorted(nulls.items()):
                    f.write(f"- `{field}`: {cnt} nulls\n")
                f.write("\n")

        f.write(f"\n## Gaps Detected\n\n**Total:** {len(gaps)}\n\n")
        if gaps:
            for g in gaps[:20]:
                f.write(f"- {g}\n")
            if len(gaps) > 20:
                f.write(f"- ... and {len(gaps) - 20} more\n")

        f.write(f"\n## Duplicate Record IDs\n\n**Total:** {len(duplicates)}\n\n")

        f.write(f"\n## Definitions Sections\n\n**Total:** {len(definitions)}\n\n")
        for d in definitions:
            f.write(f"- {d}\n")

        f.write(f"\n## Schedules Check\n\n")
        if schedule_records:
            f.write(f"**Found {len(schedule_records)} schedule-related sections.**\n")
            for s in schedule_records:
                f.write(f"- {s}\n")
        else:
            f.write(
                "**⚠️ No Schedules found in the dataset.** "
                "This is a known limitation — e.g., CrPC First Schedule "
                "(classifying offences as bailable/non-bailable) is absent.\n"
            )

        f.write("\n## Length Statistics per Act\n\n")
        f.write("| Act | Records | Avg EN chars | Avg BN chars |\n")
        f.write("|-----|---------|-------------|-------------|\n")
        for act in sorted(len_stats.keys()):
            stats = len_stats[act]
            avg_en = sum(s[0] for s in stats) // len(stats)
            avg_bn = sum(s[1] for s in stats) // len(stats)
            f.write(f"| {act} | {len(stats)} | {avg_en} | {avg_bn} |\n")

    print(f"[OK] Report written to {output_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent.parent
    in_path = project_root / "data" / "processed" / "records.jsonl"
    out_path = project_root / "reports" / "data_report.md"
    generate_report(str(in_path), str(out_path))
