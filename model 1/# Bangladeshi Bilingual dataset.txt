# Bangladeshi Bilingual Statutory Law Dataset

A structured, section-level, bilingual (Bangla–English) dataset covering seven
Bangladeshi statutory acts, built for research in low-resource legal NLP and
retrieval-augmented legal question answering.

## Overview

| | |
|---|---|
| Total records | 2,389 |
| Total columns | 18 |
| Acts covered | 7 |
| Languages | English (`_en`), Bangla (`_bn`) |
| Formats provided | JSON (`all_laws.json`), CSV (`all_laws.csv`) |
| Source | Bangladesh Ministry of Law, Justice and Parliamentary Affairs — [bdlaws.minlaw.gov.bd](http://bdlaws.minlaw.gov.bd) |

## Per-act record counts

| Act | Records |
|---|---|
| The Constitution of the People's Republic of Bangladesh | 166 |
| The Code of Civil Procedure, 1908 | 169 |
| The Code of Criminal Procedure, 1898 | 594 |
| The Companies Act, 1994 | 418 |
| Information and Communication Technology Act, 2006 | 90 |
| Bangladesh Labour Act, 2006 | 369 |
| The Penal Code, 1860 | 583 |

## Column dictionary

Each row is **one section (or Article) of one act**. Bangladeshi acts are not all
structured the same way — some use Part → Chapter → Section, some use only
Chapter → Section, some use only Part → Section (Article) — so every row shares
the same 18 columns, but which ones are filled depends on that act's actual
structure.

| Column | Meaning |
|---|---|
| `law_name_en` / `law_name_bn` | Title of the act |
| `part_no_en` / `part_no_bn` | Part number, only for acts structured into Parts (e.g. Constitution, Companies Act, CrPC) |
| `part_name_en` / `part_name_bn` | Part heading/title |
| `chapter_no_en` / `chapter_no_bn` | Chapter number, only for acts structured into Chapters (e.g. Penal Code, ICT Act, CrPC) |
| `chapter_name_en` / `chapter_name_bn` | Chapter heading/title |
| `section_no_en` / `section_no_bn` | Section (or Article, for the Constitution) number — Arabic numerals in `_en`, Bengali numerals (০–৯) in `_bn` |
| `section_name_en` / `section_name_bn` | Section/Article heading |
| `content_en` / `content_bn` | The full statutory text of the section |
| `source_language` | Which language (`en` or `bn`) was present in the *original* scraped source for this record — the other language was machine-generated. Lets you distinguish officially published text from generated translation. |
| `_source_file` | Which raw file this record came from, for traceability back to the per-act source |

## Why `null` and not `""`, `"N/A"`, or `"-"`

A `null` in `part_no_en`/`part_no_bn` etc. means **this act's structure has no
Part level at all** — there is nothing to translate or fill in, because the
concept doesn't apply. This is different from a missing translation (which
would mean the field *should* have a value but doesn't). Using a real `null`
lets any tool reading this data (pandas, a database, a retrieval pipeline)
recognize "not applicable" automatically, rather than needing custom logic to
interpret an arbitrary placeholder string.

## Missing value report

From `dataset.py` on the merged 2,389-row file:

| Column | Missing | % | Reason |
|---|---:|---:|---|
| `law_name_en` / `law_name_bn` | 0 | 0.00% | Always present |
| `part_no_en` | 1,042 | 43.62% | **Structural.** Acts with no Part-level structure |
| `part_no_bn` | 1,208 | 50.57% | Structural, **plus a known gap — see below** |
| `part_name_en` | 1,050 | 43.95% | Structural |
| `part_name_bn` | 1,216 | 50.90% | Structural, **plus a known gap — see below** |
| `chapter_no_en` / `chapter_no_bn` | 753 / 753 | 31.52% | Structural. Acts with no Chapter-level structure — identical count on both sides, as expected |
| `chapter_name_en` / `chapter_name_bn` | 764 / 764 | 31.98% | Structural, identical count on both sides |
| `section_no_en` | 0 | 0.00% | Always present |
| `section_no_bn` | 2 | 0.08% | **Not structural — data gap, needs review** |
| `section_name_en` / `section_name_bn` | 0 | 0.00% | Always present |
| `content_en` | 0 | 0.00% | Always present |
| `content_bn` | 15 | 0.63% | **Not structural — data gap, needs review** |
| `source_language` / `_source_file` | 0 | 0.00% | Always present |

**Total missing cells: 7,567** — the large majority of these are expected and
structural (Part/Chapter fields for acts that don't use that level).

### Known issues to review before publication

1. **`part_no_bn` / `part_name_bn` asymmetry.** These two columns have exactly
   166 more missing values than their English counterparts (`part_no_en`,
   `part_name_en`) — 166 being the Constitution's total record count. This
   points to the Constitution's Part-level Bangla labels (e.g. "Part I" →
   "খণ্ড I") not having been generated, likely because that file was processed
   before the label-translation step was added to the pipeline. Recommended
   fix: re-run `bd-constitution.json` through the translation script.
2. **15 records missing `content_bn`, 2 missing `section_no_bn`.** Unlike the
   Part/Chapter columns, content and section number should never legitimately
   be null — every section has statutory text and a number. These are real
   translation gaps (likely failed/skipped API calls), not structural absences,
   and should be identified and re-translated before the dataset is finalized.

## File formats

- **JSON** (`all_laws.json`): array of objects, one per section, with real
  JSON `null` for inapplicable fields.
- **CSV** (`all_laws.csv`): same 18 columns; `null` is represented as an empty
  cell (CSV has no native null type).

## License / usage

*(Add your chosen license — e.g. CC BY 4.0 — and citation instructions once
the dataset is deposited to a public repository.)*
