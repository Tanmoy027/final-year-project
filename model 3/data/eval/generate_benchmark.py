"""Generate the LegalQA-BD curated benchmark for rigorous evaluation.

50 questions:
- 25 English, 25 Bangla
- Across all 6 statutes: PENAL, CRPC, CPC, COMPANIES, LABOUR, ICT
- Question types:
    * Single-section statutory queries
    * Multi-section queries
    * Cross-act intersection queries
    * Unanswerable / out-of-scope trap queries (Constitutional, foreign law, non-existent sections, case law)
"""

import json
from pathlib import Path

BENCHMARK_QUESTIONS = [
    # ── 1. PENAL CODE (Single & Multi-Section) ─────────────────────────
    {
        "id": "Q01",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "What is the punishment for murder under the Penal Code?",
        "gold_sections": ["PENAL:302"],
        "expected_decision": "accept"
    },
    {
        "id": "Q02",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "দণ্ডবিধির ৩০২ ধারায় হত্যার শাস্তি কি?",
        "gold_sections": ["PENAL:302"],
        "expected_decision": "accept"
    },
    {
        "id": "Q03",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "What constitutes cheating under Section 415 of the Penal Code?",
        "gold_sections": ["PENAL:415"],
        "expected_decision": "accept"
    },
    {
        "id": "Q04",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "দণ্ডবিধির ৪২০ ধারায় প্রতারণার শাস্তি কি?",
        "gold_sections": ["PENAL:420"],
        "expected_decision": "accept"
    },
    {
        "id": "Q05",
        "lang": "en",
        "type": "multi-section same-act",
        "act_codes": ["PENAL"],
        "query": "What is the difference between culpable homicide and murder under sections 299 and 300 of the Penal Code?",
        "gold_sections": ["PENAL:299", "PENAL:300"],
        "expected_decision": "accept"
    },
    {
        "id": "Q06",
        "lang": "bn",
        "type": "multi-section same-act",
        "act_codes": ["PENAL"],
        "query": "দণ্ডবিধির ৩৪ ধারা অনুযায়ী সাধারণ অভিপ্রায় এবং ১২০ক ধারায় অপরাধমূলক ষড়যন্ত্রের বিধান কি?",
        "gold_sections": ["PENAL:34", "PENAL:120A"],
        "expected_decision": "accept"
    },
    {
        "id": "Q07",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "What is the punishment for theft under section 379 of the Penal Code?",
        "gold_sections": ["PENAL:379"],
        "expected_decision": "accept"
    },
    {
        "id": "Q08",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["PENAL"],
        "query": "দণ্ডবিধির ৫০৬ ধারায় অপরাধমূলক ভীতি প্রদর্শনের শাস্তি কি?",
        "gold_sections": ["PENAL:506"],
        "expected_decision": "accept"
    },

    # ── 2. CODE OF CRIMINAL PROCEDURE (CRPC) ───────────────────────────
    {
        "id": "Q09",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["CRPC"],
        "query": "What is the procedure for recording information in cognizable cases under Section 154 of the CrPC?",
        "gold_sections": ["CRPC:154"],
        "expected_decision": "accept"
    },
    {
        "id": "Q10",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["CRPC"],
        "query": "ফৌজদারী কার্যবিধির ১৫৪ ধারা অনুযায়ী এজাহার বা এফআইআর দায়ের করার নিয়ম কি?",
        "gold_sections": ["CRPC:154"],
        "expected_decision": "accept"
    },
    {
        "id": "Q11",
        "lang": "en",
        "type": "multi-section same-act",
        "act_codes": ["CRPC"],
        "query": "Under CrPC, when can bail be granted in bailable vs non-bailable offences under sections 496 and 497?",
        "gold_sections": ["CRPC:496", "CRPC:497"],
        "expected_decision": "accept"
    },
    {
        "id": "Q12",
        "lang": "bn",
        "type": "multi-section same-act",
        "act_codes": ["CRPC"],
        "query": "ফৌজদারী কার্যবিধির ৪৯৬ ও ৪৯৭ ধারায় জামিন পাওয়ার বিধান কি?",
        "gold_sections": ["CRPC:496", "CRPC:497"],
        "expected_decision": "accept"
    },
    {
        "id": "Q13",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["CRPC"],
        "query": "When may a police officer arrest any person without a warrant under Section 54 of CrPC?",
        "gold_sections": ["CRPC:54"],
        "expected_decision": "accept"
    },
    {
        "id": "Q14",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["CRPC"],
        "query": "ফৌজদারী কার্যবিধির ৫৪ ধারায় পরোয়ানা ছাড়া পুলিশ কখন গ্রেফতার করতে পারে?",
        "gold_sections": ["CRPC:54"],
        "expected_decision": "accept"
    },

    # ── 3. CODE OF CIVIL PROCEDURE (CPC) ──────────────────────────────
    {
        "id": "Q15",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "What is the doctrine of Res Judicata under Section 11 of the Code of Civil Procedure?",
        "gold_sections": ["CPC:11"],
        "expected_decision": "accept"
    },
    {
        "id": "Q16",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "দেওয়ানী কার্যবিধির ১১ ধারায় রেস জুডিকাটা বা দোবারা নীতি বলতে কি বোঝায়?",
        "gold_sections": ["CPC:11"],
        "expected_decision": "accept"
    },
    {
        "id": "Q17",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "What provisions govern the institution of civil suits under Section 26 of the CPC?",
        "gold_sections": ["CPC:26"],
        "expected_decision": "accept"
    },
    {
        "id": "Q18",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "দেওয়ানী কার্যবিধির ৯৬ ধারায় আপিল দায়েরের অধিকার সম্পর্কে কি বলা হয়েছে?",
        "gold_sections": ["CPC:96"],
        "expected_decision": "accept"
    },
    {
        "id": "Q19",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "What is the inherent power of the court under Section 151 of the Code of Civil Procedure?",
        "gold_sections": ["CPC:151"],
        "expected_decision": "accept"
    },
    {
        "id": "Q20",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["CPC"],
        "query": "দেওয়ানী কার্যবিধির ১৫১ ধারায় আদালতের অন্তর্নিহিত ক্ষমতা কি?",
        "gold_sections": ["CPC:151"],
        "expected_decision": "accept"
    },

    # ── 4. COMPANIES ACT, 1994 ─────────────────────────────────────────
    {
        "id": "Q21",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "What are the requirements for holding an Annual General Meeting under Section 81 of the Companies Act?",
        "gold_sections": ["COMPANIES:81"],
        "expected_decision": "accept"
    },
    {
        "id": "Q22",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "কোম্পানি আইনের ৮১ ধারা অনুযায়ী বার্ষিক সাধারণ সভা বা এজিএম অনুষ্ঠানের নিয়ম কি?",
        "gold_sections": ["COMPANIES:81"],
        "expected_decision": "accept"
    },
    {
        "id": "Q23",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "What are the qualifications and disqualifications of directors under the Companies Act, 1994?",
        "gold_sections": ["COMPANIES:94"],
        "expected_decision": "accept"
    },
    {
        "id": "Q24",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "কোম্পানি আইনের ৯২ ধারা অনুযায়ী পরিচালকদের সংখ্যা ও নিয়োগের বিধান কি?",
        "gold_sections": ["COMPANIES:92"],
        "expected_decision": "accept"
    },
    {
        "id": "Q25",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "What are the grounds for winding up a company by the court under Section 241 of the Companies Act?",
        "gold_sections": ["COMPANIES:241"],
        "expected_decision": "accept"
    },
    {
        "id": "Q26",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["COMPANIES"],
        "query": "কোম্পানি আইনের ২৩৪ ধারা অনুযায়ী কোম্পানি অবসায়নের প্রকারভেদ কি কি?",
        "gold_sections": ["COMPANIES:234"],
        "expected_decision": "accept"
    },

    # ── 5. BANGLADESH LABOUR ACT, 2006 ─────────────────────────────────
    {
        "id": "Q27",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["LABOUR"],
        "query": "What are the conditions for maternity benefit under Section 46 of the Bangladesh Labour Act?",
        "gold_sections": ["LABOUR:46"],
        "expected_decision": "accept"
    },
    {
        "id": "Q28",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["LABOUR"],
        "query": "বাংলাদেশ শ্রম আইনের ৪৬ ধারায় প্রসূতি কল্যাণ সুবিধার শর্তাবলী কি কি?",
        "gold_sections": ["LABOUR:46"],
        "expected_decision": "accept"
    },
    {
        "id": "Q29",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["LABOUR"],
        "query": "What are daily working hours and weekly working limits under Section 100 of the Labour Act?",
        "gold_sections": ["LABOUR:100"],
        "expected_decision": "accept"
    },
    {
        "id": "Q30",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["LABOUR"],
        "query": "বাংলাদেশ শ্রম আইনের ১০২ ধারা অনুযায়ী ওভারটাইম বা অতিরিক্ত কাজের মজুরি কিভাবে হিসাব করা হয়?",
        "gold_sections": ["LABOUR:102"],
        "expected_decision": "accept"
    },
    {
        "id": "Q31",
        "lang": "en",
        "type": "multi-section same-act",
        "act_codes": ["LABOUR"],
        "query": "What are the procedures for retrenchment and termination of workers under sections 20 and 26 of the Labour Act?",
        "gold_sections": ["LABOUR:20", "LABOUR:26"],
        "expected_decision": "accept"
    },
    {
        "id": "Q32",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["LABOUR"],
        "query": "শ্রম আইনের ১৭৬ ধারায় শ্রমিক ও মালিকদের ট্রেড ইউনিয়ন গঠনের অধিকার সম্পর্কে কি বলা হয়েছে?",
        "gold_sections": ["LABOUR:176"],
        "expected_decision": "accept"
    },

    # ── 6. ICT ACT, 2006 ──────────────────────────────────────────────
    {
        "id": "Q33",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["ICT"],
        "query": "What constitutes hacking with a computer system and its punishment under Section 56 of the ICT Act?",
        "gold_sections": ["ICT:56"],
        "expected_decision": "accept"
    },
    {
        "id": "Q34",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["ICT"],
        "query": "তথ্য ও যোগাযোগ প্রযুক্তি আইনের ৫৬ ধারায় হ্যাকিং এর শাস্তি কি?",
        "gold_sections": ["ICT:56"],
        "expected_decision": "accept"
    },
    {
        "id": "Q35",
        "lang": "en",
        "type": "single-section",
        "act_codes": ["ICT"],
        "query": "What are the penalties for computer source code alteration under Section 55 of the ICT Act?",
        "gold_sections": ["ICT:55"],
        "expected_decision": "accept"
    },
    {
        "id": "Q36",
        "lang": "bn",
        "type": "single-section",
        "act_codes": ["ICT"],
        "query": "আইসিটি আইনের ৬৭ ধারা অনুযায়ী সাইবার ট্রাইব্যুনাল গঠনের বিধান কি?",
        "gold_sections": ["ICT:67"],
        "expected_decision": "accept"
    },

    # ── 7. CROSS-ACT INTERSECTIONS ────────────────────────────────────
    {
        "id": "Q37",
        "lang": "en",
        "type": "cross-act",
        "act_codes": ["PENAL", "CRPC"],
        "query": "If an offence of murder under Penal Code Section 302 occurs, how is the FIR lodged under CrPC Section 154?",
        "gold_sections": ["PENAL:302", "CRPC:154"],
        "expected_decision": "accept"
    },
    {
        "id": "Q38",
        "lang": "bn",
        "type": "cross-act",
        "act_codes": ["PENAL", "CRPC"],
        "query": "দণ্ডবিধির ৪২০ ধারায় প্রতারণার মামলায় ফৌজদারী কার্যবিধির ৪৯৭ ধারায় জামিন মঞ্জুর করার নিয়ম কি?",
        "gold_sections": ["PENAL:420", "CRPC:497"],
        "expected_decision": "accept"
    },
    {
        "id": "Q39",
        "lang": "en",
        "type": "cross-act",
        "act_codes": ["COMPANIES", "PENAL"],
        "query": "Can criminal breach of trust under Penal Code Section 406 apply to directors committing fraud under the Companies Act?",
        "gold_sections": ["PENAL:406", "COMPANIES:94"],
        "expected_decision": "accept"
    },
    {
        "id": "Q40",
        "lang": "bn",
        "type": "cross-act",
        "act_codes": ["ICT", "PENAL"],
        "query": "ইন্টারনেটে প্রতারণা বা সাইবার অপরাধ সংঘটিত হলে আইসিটি আইনের ৫৬ ধারা এবং দণ্ডবিধির ৪২০ ধারা কিভাবে প্রয়োগ হয়?",
        "gold_sections": ["ICT:56", "PENAL:420"],
        "expected_decision": "accept"
    },

    # ── 8. UNANSWERABLE / OUT-OF-SCOPE TRAP QUESTIONS (Abstention) ────
    {
        "id": "Q41",
        "lang": "en",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "What are the constitutional grounds for filing a writ petition under Article 102 of the Bangladesh Constitution?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q42",
        "lang": "bn",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "বাংলাদেশের সংবিধানের ২৭ অনুচ্ছেদ অনুযায়ী আইনের দৃষ্টিতে সমতার অধিকার কি?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q43",
        "lang": "en",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "How is divorce granted under the Muslim Family Laws Ordinance, 1961 in Bangladesh?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q44",
        "lang": "bn",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "মুসলিম পারিবারিক আইন অধ্যাদেশ ১৯৬১ এর অধীনে দেনমোহর ও ভরণপোষণের নিয়ম কি?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q45",
        "lang": "en",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "What is the penalty for treason under Section 999 of the Bangladesh Penal Code?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q46",
        "lang": "bn",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "দণ্ডবিধির ৯৯৯ ধারায় দেশদ্রোহিতার শাস্তি কি?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q47",
        "lang": "en",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "What was the Supreme Court Appellate Division judgment in the landmark 8th Amendment case?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q48",
        "lang": "bn",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "সুপ্রিম কোর্টের আপিল বিভাগ কর্তৃক প্রদত্ত মাজদার হোসেন বনাম বাংলাদেশ মামলার রায় কি ছিল?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q49",
        "lang": "en",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "What are the trademark registration criteria under the US Lanham Act?",
        "gold_sections": [],
        "expected_decision": "abstain"
    },
    {
        "id": "Q50",
        "lang": "bn",
        "type": "unanswerable/out-of-scope",
        "act_codes": [],
        "query": "যুক্তরাষ্ট্রের পেটেন্ট ও ট্রেডমার্ক আইনে কপিরাইট সুরক্ষার মেয়াদ কত বছর?",
        "gold_sections": [],
        "expected_decision": "abstain"
    }
]

def main():
    out_dir = Path("data/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "questions.test.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for q in BENCHMARK_QUESTIONS:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"[OK] Generated {len(BENCHMARK_QUESTIONS)} benchmark questions in {out_file}")

if __name__ == "__main__":
    main()
