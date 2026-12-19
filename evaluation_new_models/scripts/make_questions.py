"""Write the 40 test questions and 10 follow-up conversations.

The 40 sections were drawn at random from model 3/data/processed/records.jsonl
(seed 2026, sections of 250-2,500 characters, repealed/omitted text skipped;
quota PENAL 9, CRPC 9, COMPANIES 7, LABOUR 7, CPC 4, ICT 4). The question for each
section was then written by hand from its text. gold_a is System A's record id,
gold_b is System B's node id for the same section.
"""
import json, pathlib, re
HERE = pathlib.Path(__file__).resolve().parent.parent
REC = HERE.parent / "model 3" / "data" / "processed" / "records.jsonl"
recs = {r["record_id"]: r for r in map(json.loads, open(REC, encoding="utf-8"))}
B = {"PENAL": "PC", "CRPC": "CrPC", "COMPANIES": "CA", "LABOUR": "BLA", "CPC": "CPC", "ICT": "ICT"}

Q = [  # (record_id, difficulty, lang, question)
 ("PENAL:112#2", "hard", "en", "A man urged his friend to resist a public servant who was seizing goods, and while resisting, the friend also badly injured the officer. Can the man who urged him be punished for both offences?"),
 ("PENAL:208", "normal", "bn", "কেউ যদি প্রতারণা করে নিজের বিরুদ্ধে অপ্রাপ্য টাকার জন্য ডিক্রি জারি হতে দেয়, তার শাস্তি কী?"),
 ("PENAL:299", "easy", "en", "What is culpable homicide under Section 299 of the Penal Code?"),
 ("PENAL:304", "easy", "bn", "দণ্ডবিধির ৩০৪ ধারায় খুন নয় এমন অপরাধজনক নরহত্যার শাস্তি কী?"),
 ("PENAL:386", "normal", "en", "What is the punishment for extortion by threatening someone with death or grievous hurt?"),
 ("PENAL:509", "hard", "bn", "রাস্তায় এক লোক একজন নারীকে অপমান করার উদ্দেশ্যে অশ্লীল অঙ্গভঙ্গি করেছে। আইনে তার কী শাস্তি হতে পারে?"),
 ("PENAL:104#2", "hard", "en", "If a thief is stealing from my house at night, am I allowed to kill him in private defence?"),
 ("PENAL:165B", "normal", "en", "Is a person who was forced or threatened into giving a bribe to a public servant treated as an abettor of the offence?"),
 ("PENAL:358", "easy", "bn", "দণ্ডবিধির ৩৫৮ ধারা অনুযায়ী গুরুতর ও আকস্মিক প্ররোচনায় আক্রমণের শাস্তি কী?"),
 ("CRPC:440#2", "normal", "en", "Does a party have a right to be heard when a criminal court is using its revision powers?"),
 ("CRPC:387", "hard", "bn", "একটি আদালত জরিমানা আদায়ের জন্য পরোয়ানা দিয়েছে, কিন্তু আসামির সম্পত্তি অন্য জেলায় আছে। সেই সম্পত্তি কীভাবে ক্রোক ও বিক্রি করা যাবে?"),
 ("CRPC:238", "normal", "bn", "যে লঘু অপরাধের অভিযোগ আনা হয়নি, সেই অপরাধে কি আসামিকে দোষী সাব্যস্ত করা যায়?"),
 ("CRPC:540", "easy", "en", "What power does a court have under Section 540 of the CrPC to summon a material witness?"),
 ("CRPC:440", "normal", "bn", "জামিনদার গ্রহণ করতে অস্বীকার করার আদেশের বিরুদ্ধে কোথায় আপিল করা যায়?"),
 ("CRPC:379", "easy", "en", "Under the CrPC, what must the High Court Division do after it confirms a death sentence sent by the Court of Session?"),
 ("CRPC:517", "hard", "en", "After a theft trial ends, the police still hold the stolen motorcycle as evidence. What can the court order about that property?"),
 ("CRPC:537", "normal", "bn", "অভিযোগ বা সমনে ভুল বা অনিয়ম থাকলে কি আপিলে রায় বাতিল হয়ে যায়?"),
 ("CRPC:530", "hard", "en", "A magistrate who had no legal power to do so issued an order under section 144. What happens to those proceedings?"),
 ("COMPANIES:328", "normal", "bn", "অবসায়ন শুরু হওয়ার পর আদালতের অনুমতি ছাড়া কোম্পানির সম্পত্তি ক্রোক করা কি বৈধ?"),
 ("COMPANIES:391", "hard", "bn", "বাংলাদেশের বাইরে নিবন্ধিত একটি কোম্পানির বাংলাদেশে সম্পত্তি আছে। সেই সম্পত্তির উপর চার্জের ক্ষেত্রে কোম্পানি আইনের কোন বিধান প্রযোজ্য হবে?"),
 ("COMPANIES:298", "easy", "bn", "কোম্পানি আইনের ২৯৮ ধারায় স্বেচ্ছায় অবসায়নের সময় পাওনাদারদের সভা সম্পর্কে কী বলা আছে?"),
 ("COMPANIES:155", "normal", "en", "When directors issue additional shares, must the shares first be offered to the existing members?"),
 ("COMPANIES:3", "easy", "en", "Which court has jurisdiction under the Companies Act, 1994?"),
 ("COMPANIES:51", "hard", "en", "A shareholder surrenders his share warrant to the company. How must the company update its register of members?"),
 ("COMPANIES:67", "hard", "bn", "কোম্পানির শেয়ার মূলধন কমানোর পর সদস্যদের দায় কতটুকু থাকে, আর কোনো পাওনাদার বাদ পড়লে কী হয়?"),
 ("LABOUR:176", "easy", "bn", "শ্রম আইনের ১৭৬ ধারা অনুযায়ী শ্রমিকদের ট্রেড ইউনিয়ন গঠনের অধিকার কী?"),
 ("LABOUR:60", "easy", "en", "What does Section 60 of the Bangladesh Labour Act say about dustbins in an establishment?"),
 ("LABOUR:298", "hard", "bn", "মালিক তিন মাসের বেশি সময় ধরে শ্রমিকদের মজুরি থেকে কাটা প্রভিডেন্ট ফান্ডের টাকা জমা দেননি। আইনে এটা কী অপরাধ এবং শাস্তি কী?"),
 ("LABOUR:8", "easy", "en", "Under Section 8 of the Bangladesh Labour Act, who must record and sign the entries in a worker's service book?"),
 ("LABOUR:320", "normal", "bn", "চা বাগান শ্রমিক ভবিষ্য তহবিলের নিয়ন্ত্রকের দায়িত্ব কী?"),
 ("LABOUR:192", "hard", "en", "Some workers started collecting extra money for a trade union that is not registered yet. Is that allowed?"),
 ("LABOUR:128#2", "normal", "bn", "শ্রমিককে দেওয়া বাসস্থান বা সুবিধার জন্য কি মজুরি থেকে টাকা কাটা যায়?"),
 ("CPC:73", "normal", "en", "How is the money from an execution sale shared when several decree-holders have applied against the same judgment-debtor?"),
 ("CPC:48", "easy", "bn", "দেওয়ানি কার্যবিধির ৪৮ ধারা অনুযায়ী ডিক্রি জারির আবেদনের সময়সীমা কত বছর?"),
 ("CPC:66", "hard", "en", "I paid for land bought at a court auction, but the sale certificate is in my brother's name. Can I sue him saying he bought it on my behalf?"),
 ("CPC:67", "easy", "en", "What power does the Government have under Section 67 of the Code of Civil Procedure about sales of land in execution of decrees?"),
 ("ICT:64", "normal", "bn", "মিথ্যা ইলেকট্রনিক স্বাক্ষর সার্টিফিকেট প্রকাশ করার শাস্তি কী?"),
 ("ICT:86", "hard", "bn", "সরল বিশ্বাসে নেওয়া কোনো পদক্ষেপের কারণে ক্ষতি হলে কি তথ্য ও যোগাযোগ প্রযুক্তি আইনের অধীনে নিয়ন্ত্রকের বিরুদ্ধে মামলা করা যায়?"),
 ("ICT:14", "normal", "en", "Under the ICT Act, how can the receipt of an electronic record be acknowledged?"),
 ("ICT:59", "easy", "bn", "তথ্য ও যোগাযোগ প্রযুক্তি আইনের ৫৯ ধারায় নিয়ন্ত্রকের নির্দেশ অমান্য করার শাস্তি কী?"),
]
out = open(HERE / "questions_40.jsonl", "w", encoding="utf-8")
for i, (rid, diff, lang, q) in enumerate(Q, 1):
    r = recs[rid]
    out.write(json.dumps({"id": f"N{i:02d}", "lang": lang, "difficulty": diff, "act": r["act_code"],
        "query": q, "gold_a": [rid], "gold_b": [f"{B[r['act_code']]}_{r['section_no_en']}"],
        "gold_section": f"{r['law_name_en']} s.{r['section_no_en']} {r['section_name_en']}"}, ensure_ascii=False) + "\n")
out.close()

F = [  # (turn1, gold1, lang1, turn2, gold2, lang2, kind)
 ("What is theft under the Penal Code?", ["PENAL:378"], "en", "What is the punishment for it?", ["PENAL:379"], "en", "pronoun"),
 ("What is culpable homicide under the Penal Code?", ["PENAL:299"], "en", "What if it does not amount to murder, what is the punishment then?", ["PENAL:304"], "en", "pronoun"),
 ("What is cheating under Section 415 of the Penal Code?", ["PENAL:415"], "en", "And how long can someone go to jail for that?", ["PENAL:417"], "en", "pronoun"),
 ("শ্রম আইনে একজন প্রাপ্তবয়স্ক শ্রমিক কত দিনের বার্ষিক ছুটি পান?", ["LABOUR:117"], "bn", "আর উৎসব ছুটি কত দিন?", ["LABOUR:118"], "bn", "elliptical"),
 ("When may the police arrest someone without a warrant?", ["CRPC:74"], "en", "After that arrest, how long can they keep the person before taking him to a magistrate?", ["CRPC:61#2", "CRPC:60"], "en", "pronoun"),
 ("শ্রম আইনে একজন নারী শ্রমিক কত দিনের প্রসূতি কল্যাণ সুবিধা পান?", ["LABOUR:46"], "bn", "সেই সুবিধার টাকা কীভাবে হিসাব করা হয়?", ["LABOUR:48"], "bn", "elliptical"),
 ("In what situations can the court wind up a company?", ["COMPANIES:241"], "en", "Who can file the application for it?", ["COMPANIES:245"], "en", "pronoun"),
 ("What is extortion under the Penal Code?", ["PENAL:383"], "en", "এর শাস্তি কী?", ["PENAL:384"], "bn", "language switch EN->BN"),
 ("দণ্ডবিধিতে চুরি কাকে বলে?", ["PENAL:378"], "bn", "Is the punishment higher if the theft happens inside a house?", ["PENAL:380"], "en", "language switch BN->EN"),
 ("What is the punishment for murder under the Penal Code?", ["PENAL:302"], "en", "What does the Labour Act say about annual leave with wages?", ["LABOUR:117"], "en", "topic change (must not reuse old topic)"),
]
out = open(HERE / "followups_10.jsonl", "w", encoding="utf-8")
for i, (q1, g1, l1, q2, g2, l2, kind) in enumerate(F, 1):
    for g in g1 + g2: assert g in recs, g
    out.write(json.dumps({"id": f"F{i:02d}", "kind": kind, "turn1": {"query": q1, "gold_a": g1, "lang": l1},
                          "turn2": {"query": q2, "gold_a": g2, "lang": l2}}, ensure_ascii=False) + "\n")
out.close()
import collections
print(len(Q), collections.Counter(d for _, d, _, _ in Q), collections.Counter(l for _, _, l, _ in Q), len(F))
