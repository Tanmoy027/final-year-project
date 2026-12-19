import type { Citation } from "./types";

export interface OfficialSource {
  code: string;
  url: string;
  en: string;
  bn: string;
}

/** Official page of each Act on the Laws of Bangladesh website (bdlaws.minlaw.gov.bd). */
const SOURCES: Record<string, OfficialSource> = {
  PENAL: { code: "PENAL", url: "https://bdlaws.minlaw.gov.bd/act-details-11.html", en: "Penal Code, 1860", bn: "দণ্ডবিধি, ১৮৬০" },
  CRPC: { code: "CRPC", url: "https://bdlaws.minlaw.gov.bd/act-details-75.html", en: "Code of Criminal Procedure, 1898", bn: "ফৌজদারি কার্যবিধি, ১৮৯৮" },
  CPC: { code: "CPC", url: "https://bdlaws.minlaw.gov.bd/act-details-86.html", en: "Code of Civil Procedure, 1908", bn: "দেওয়ানি কার্যবিধি, ১৯০৮" },
  ICT: { code: "ICT", url: "https://bdlaws.minlaw.gov.bd/act-details-950.html", en: "ICT Act, 2006", bn: "তথ্য ও যোগাযোগ প্রযুক্তি আইন, ২০০৬" },
  LABOUR: { code: "LABOUR", url: "https://bdlaws.minlaw.gov.bd/act-952.html", en: "Bangladesh Labour Act, 2006", bn: "বাংলাদেশ শ্রম আইন, ২০০৬" },
  COMPANIES: { code: "COMPANIES", url: "https://bdlaws.minlaw.gov.bd/act-details-788.html", en: "Companies Act, 1994", bn: "কোম্পানী আইন, ১৯৯৪" },
  CONST: { code: "CONST", url: "https://bdlaws.minlaw.gov.bd/act-details-367.html", en: "Constitution of Bangladesh", bn: "বাংলাদেশের সংবিধান" },
};

/** Older saved answers have no act_code, so fall back to the law name in the label. */
function codeFromLabel(law: string): string | undefined {
  const l = law.toLowerCase();
  if (l.includes("penal code")) return "PENAL";
  if (l.includes("criminal procedure")) return "CRPC";
  if (l.includes("civil procedure")) return "CPC";
  if (l.includes("information and communication technology")) return "ICT";
  if (l.includes("labour act")) return "LABOUR";
  if (l.includes("companies act")) return "COMPANIES";
  if (l.includes("constitution")) return "CONST";
  return undefined;
}

export function officialSource(c: Citation): OfficialSource | undefined {
  const code = c.act_code || codeFromLabel(c.law || "");
  const known = code ? SOURCES[code] : undefined;
  if (!known) return undefined;
  return c.source_url ? { ...known, url: c.source_url } : known;
}

/** The Acts behind a list of citations, each once, in citation order. */
export function officialSources(citations: Citation[]): OfficialSource[] {
  const seen = new Map<string, OfficialSource>();
  for (const c of citations) {
    const s = officialSource(c);
    if (s && !seen.has(s.code)) seen.set(s.code, s);
  }
  return [...seen.values()];
}

/** "The Penal Code, 1860 — s.302 Punishment for murder" → "s.302" */
export function sectionRef(c: Citation): string | undefined {
  const m = (c.law || "").match(/s\.\s*([0-9]+[A-Za-z]*)/);
  return m ? m[1] : undefined;
}
