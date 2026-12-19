import json, html, sys
out = sys.argv[1]
r1 = {
 "law_name_en": "The Code of Criminal Procedure, 1898",
 "law_name_bn": "ফৌজদারি কার্যবিধি, ১৮৯৮",
 "part_no_en": "Part III", "part_no_bn": "খণ্ড III",
 "part_name_en": "GENERAL PROVISIONS", "part_name_bn": "সাধারণ বিধানাবলী",
 "chapter_no_en": "Chapter VI", "chapter_no_bn": "অধ্যায় VI",
 "chapter_name_en": "OF PROCESSES TO COMPEL APPEARANCE",
 "chapter_name_bn": "হাজিরা দিতে বাধ্য করার প্রক্রিয়া",
 "section_no_en": "77", "section_no_bn": "৭৭",
 "section_name_en": "Warrants to whom directed",
 "section_name_bn": "ওয়ারেন্ট কাকে নির্দেশ দেওয়া হয়েছে",
 "content_en": "(1) A warrant of arrest shall ordinarily be directed to one or more police-officers, 86 [and, when issued by a Metropolitan Magistrate, shall always be so directed; but any other Court] issuing such a warrant may, if its immediate execution is necessary and no police-officer is immediately available, direct it to any other person or persons; and such person or persons shall execute the same.",
 "content_bn": "(1) একটি গ্রেপ্তারি পরোয়ানা সাধারণত এক বা একাধিক পুলিশ কর্মকর্তার উদ্দেশ্যে জারি করা হবে, 86 [এবং, যখন একজন মেট্রোপলিটন ম্যাজিস্ট্রেট দ্বারা জারি করা হয়, তখন সর্বদা সেভাবেই নির্দেশিত হবে; কিন্তু অন্য কোনো আদালত] এই ধরনের পরোয়ানা জারি করার সময়, যদি এর অবিলম্বে কার্যকর করা প্রয়োজন হয় এবং তাৎক্ষণিকভাবে কোনো পুলিশ কর্মকর্তা উপলব্ধ না থাকেন, তবে এটি অন্য কোনো ব্যক্তি বা ব্যক্তিদের উদ্দেশ্যে নির্দেশ দিতে পারে; এবং উক্ত ব্যক্তি বা ব্যক্তিরা তা কার্যকর করবেন।",
 "source_language": "bn",
 "_source_file": "code_of_criminal_procedure_bilingual.json",
}
r2 = {
 "law_name_en": "The Constitution of the People’s Republic of Bangladesh",
 "law_name_bn": "গণপ্রজাতন্ত্রী বাংলাদেশের সংবিধান",
 "part_no_en": "Part XI", "part_no_bn": "একাদশ ভাগ",
 "part_name_en": "MISCELLANEOUS", "part_name_bn": "বিবিধ",
 "chapter_no_en": None, "chapter_no_bn": None,
 "chapter_name_en": None, "chapter_name_bn": None,
 "section_no_en": "152", "section_no_bn": "১৫২",
 "section_name_en": "Interpretation", "section_name_bn": "ব্যাখ্যা",
 "content_en": "152. (1) In this Constitution, except where the subject or context otherwise requires – “administrative unit” means a district or other area designated by law for the purposes of article 59; \"the Appellate Division\" means the Appellate Division of the Supreme Court; “article” means an article of this Constitution; … ",
 "content_bn": "১৫২। (১) বিষয় বা প্রসঙ্গের প্রয়োজনে অন্যরূপ না হইলে এই সংবিধানে অধিবেশন\" (সংসদ-প্রসঙ্গে) অর্থ এই সংবিধান-প্রবর্তনের পর কিংবা একবার স্থগিত হইবার বা ভাঙ্গিয়া যাইবার পর সংসদ যখন প্রথম মিলিত হয় তখন হইতে সংসদ স্থগিত হওয়া বা ভাঙ্গিয়া যাওয়া পর্যন্ত বৈঠকসমূহ; \"অনুচ্ছেদ\" অর্থ এই সংবিধানের কোন অনুচ্ছেদ; … ",
 "source_language": "bn",
 "_source_file": "bd-constitution.json",
}
def render(rec):
    lines = ["{"]
    items = list(rec.items())
    for i,(k,v) in enumerate(items):
        comma = "," if i < len(items)-1 else ""
        if v is None:
            val = '<span class="n">null</span>'
        else:
            val = '<span class="s">' + html.escape(json.dumps(v, ensure_ascii=False)) + '</span>'
        lines.append(f'<div class="kv"><span class="k">"{k}"</span>: {val}{comma}</div>')
    lines.append("}")
    return "\n".join(lines)
style = """<style>
@page { size: 170mm 400mm; margin: 0; }
body { margin: 0; padding: 2mm; width: 166mm; font-family: Consolas, 'Nirmala UI', monospace; font-size: 8.4pt; line-height: 1.38; color: #111; }
.rec { border: 0.6pt solid #888; background: #f6f7f9; padding: 2.2mm 3mm; }
.kv { padding-left: 5mm; text-indent: -2.5mm; margin-left: 2.5mm; text-align: justify; }
.k { color: #1a3e8c; } .s { color: #1d5e2a; } .n { color: #8a2be2; font-weight: bold; }
</style>"""
base = out[:-5] if out.endswith(".html") else out
for name, rec in (("_crpc", r1), ("_constitution", r2)):
    doc = '<!DOCTYPE html><html><head><meta charset="utf-8">' + style + '</head><body><div class="rec">' + render(rec) + '</div></body></html>'
    open(base + name + ".html", "w", encoding="utf-8").write(doc)
