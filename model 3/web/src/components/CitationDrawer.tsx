import { useEffect, useState } from "react";
import { AlertTriangle, ExternalLink, X } from "lucide-react";
import { useApp } from "../context";
import type { Citation } from "../types";
import { format } from "../i18n";
import { officialSource, sectionRef } from "../officialSources";

function riskLevel(risk: number | undefined): "low" | "medium" | "high" {
  if (risk === undefined || risk === null) return "low";
  if (risk >= 0.5) return "high";
  if (risk >= 0.25) return "medium";
  return "low";
}

export default function CitationDrawer({ citation, onClose }: { citation: Citation | null; onClose: () => void }) {
  const { t, lang } = useApp();
  const [view, setView] = useState<"orig" | "trans">("orig");

  useEffect(() => setView("orig"), [citation?.eid, citation?.law]);

  useEffect(() => {
    if (!citation) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [citation, onClose]);

  if (!citation) return null;

  const hasTrans = Boolean(citation.text_trans && citation.text_trans.trim());
  const original = citation.text_orig || citation.text_snippet || "";
  const text = view === "trans" && hasTrans ? citation.text_trans! : original;
  const level = riskLevel(citation.translation_risk);
  const title = lang === "bn" && citation.law_bn ? citation.law_bn : citation.law;
  const isBangla = (view === "orig" && citation.orig_lang === "bn") || (view === "trans" && citation.orig_lang === "en");
  const source = officialSource(citation);
  const sec = sectionRef(citation);
  const riskLabel = level === "high" ? t.riskHigh : level === "medium" ? t.riskMedium : t.riskLow;
  const riskClass =
    level === "high"
      ? "bg-red-50 text-red-700 dark:bg-red-950/40 dark:text-red-300"
      : level === "medium"
        ? "bg-amber-50 text-amber-800 dark:bg-amber-950/40 dark:text-amber-300"
        : "bg-emerald-50 text-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300";

  return (
    <>
      <div className="fixed inset-0 z-30 bg-black/20 lg:hidden" onClick={onClose} />
      <aside className="animate-fade-up fixed inset-y-0 right-0 z-40 flex w-full max-w-md flex-col border-l border-zinc-200 bg-white shadow-xl dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex items-start gap-3 border-b border-zinc-200 p-4 dark:border-zinc-800">
          <span className="mt-0.5 rounded-md bg-brand-50 px-2 py-0.5 text-xs font-semibold text-brand-700 dark:bg-brand-800/40 dark:text-brand-100">
            {citation.eid}
          </span>
          <div className="min-w-0 flex-1">
            <div className="text-xs font-medium uppercase tracking-wide text-zinc-500">{t.citation}</div>
            <h3 className="font-semibold leading-snug">{title}</h3>
          </div>
          <button onClick={onClose} className="rounded-md p-1 hover:bg-zinc-100 dark:hover:bg-zinc-800" aria-label={t.close}>
            <X className="size-5" />
          </button>
        </div>

        {source && (
          <a
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            className="mx-4 mt-3 flex items-start gap-2 rounded-lg border border-brand-500/40 bg-brand-50/60 p-2.5 text-sm hover:bg-brand-50 dark:bg-brand-800/20 dark:hover:bg-brand-800/30"
          >
            <ExternalLink className="mt-0.5 size-4 shrink-0 text-brand-700 dark:text-brand-500" />
            <span className="min-w-0">
              <span className="block font-medium text-brand-700 dark:text-brand-500">{t.verifyOfficial}</span>
              <span className={`block text-xs text-zinc-600 dark:text-zinc-400 ${lang === "bn" ? "bn" : ""}`}>
                {sec
                  ? format(t.verifyHint, { act: lang === "bn" ? source.bn : source.en, sec })
                  : format(t.verifyHintNoSec, { act: lang === "bn" ? source.bn : source.en })}
              </span>
            </span>
          </a>
        )}

        <div className="flex items-center justify-between gap-2 px-4 pt-3">
          {hasTrans ? (
            <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 text-sm dark:bg-zinc-800">
              {(["orig", "trans"] as const).map((v) => (
                <button
                  key={v}
                  onClick={() => setView(v)}
                  className={`rounded-md px-3 py-1 ${
                    view === v ? "bg-white font-medium shadow-sm dark:bg-zinc-700" : "text-zinc-600 dark:text-zinc-400"
                  }`}
                >
                  {v === "orig" ? t.officialText : t.translatedText}
                </button>
              ))}
            </div>
          ) : (
            <span className="text-sm font-medium text-zinc-600 dark:text-zinc-400">{t.officialText}</span>
          )}
          {hasTrans && (
            <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${riskClass}`}>
              {t.translationRisk}: {riskLabel}
            </span>
          )}
        </div>

        {view === "trans" && level !== "low" && (
          <div className="mx-4 mt-3 flex gap-2 rounded-lg bg-amber-50 p-2.5 text-xs text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">
            <AlertTriangle className="size-4 shrink-0" />
            The machine translation of this section may differ from the official wording. Rely on the official text.
          </div>
        )}

        <div className={`scrollbar-thin flex-1 overflow-y-auto whitespace-pre-wrap p-4 text-[15px] leading-relaxed ${isBangla ? "bn" : ""}`}>
          {text}
        </div>
      </aside>
    </>
  );
}
