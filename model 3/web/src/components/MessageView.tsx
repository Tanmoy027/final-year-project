import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AlertCircle,
  Brain,
  Check,
  ChevronDown,
  CircleHelp,
  Copy,
  ExternalLink,
  History,
  Loader2,
  MessageSquareText,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { useApp } from "../context";
import { format } from "../i18n";
import type { Citation, MemoryUsage, Message, Stage } from "../types";
import { LogoMark } from "./Logo";
import { officialSources } from "../officialSources";

const BANGLA = /[ঀ-৿]/;

/** Turn [E1] / [E1, E2] markers into links that the renderer shows as citation chips. */
function linkCitations(text: string): string {
  return text.replace(/\[((?:E\d+)(?:\s*,\s*E\d+)*)\]/g, (_, ids: string) =>
    ids
      .split(",")
      .map((id) => `[${id.trim()}](#cite-${id.trim()})`)
      .join(" "),
  );
}

function MemoryNote({ usage }: { usage?: MemoryUsage }) {
  const { t } = useApp();
  if (!usage) return null;
  const parts: { icon: typeof Brain; label: string }[] = [];
  if (usage.history_messages > 0)
    parts.push({ icon: MessageSquareText, label: format(t.earlierMessages, { n: usage.history_messages }) });
  if (usage.used_summary) parts.push({ icon: MessageSquareText, label: t.chatSummary });
  if (usage.user_memories > 0)
    parts.push({
      icon: Brain,
      label: usage.user_memories === 1 ? t.savedMemory : format(t.savedMemories, { n: usage.user_memories }),
    });
  for (const p of usage.past_chats) parts.push({ icon: History, label: `${t.pastChat}: ${p.title}` });
  if (parts.length === 0) return null;
  return (
    <div className="flex flex-wrap items-center gap-1.5 text-xs text-zinc-500">
      <span className="font-medium">{t.memoryUsed}:</span>
      {parts.map((p, i) => (
        <span key={i} className="inline-flex items-center gap-1 rounded-full bg-zinc-100 px-2 py-0.5 dark:bg-zinc-800">
          <p.icon className="size-3" />
          <span className="max-w-[220px] truncate">{p.label}</span>
        </span>
      ))}
    </div>
  );
}

function DecisionBadge({ message }: { message: Message }) {
  const { t } = useApp();
  const trust = message.meta.trust_score;
  if (message.kind === "answer") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-800 dark:bg-emerald-950/50 dark:text-emerald-300">
        <ShieldCheck className="size-3.5" />
        {t.verified}
        {typeof trust === "number" && <span className="opacity-75">· {t.trust} {trust.toFixed(2)}</span>}
      </span>
    );
  }
  if (message.kind === "clarify") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-50 px-2.5 py-0.5 text-xs font-medium text-sky-800 dark:bg-sky-950/50 dark:text-sky-300">
        <CircleHelp className="size-3.5" />
        {t.clarify}
      </span>
    );
  }
  if (message.kind === "error") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-red-50 px-2.5 py-0.5 text-xs font-medium text-red-700 dark:bg-red-950/50 dark:text-red-300">
        <AlertCircle className="size-3.5" />
        {t.error}
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-950/50 dark:text-amber-300">
      <ShieldAlert className="size-3.5" />
      {t.withheld}
      {typeof trust === "number" && <span className="opacity-75">· {t.trust} {trust.toFixed(2)}</span>}
    </span>
  );
}

// The step that normally runs after each pipeline node (used to label the step in progress).
const NEXT_STEP: Record<string, string> = {
  query_analyst: "act_retriever",
  act_retriever: "xref_walker",
  xref_walker: "evidence_curator",
  evidence_curator: "reasoner",
  rewrite_query: "act_retriever",
  reasoner: "verifier",
  verifier: "trust_gate",
};

function StageList({ stages, running }: { stages: Stage[]; running: boolean }) {
  const { t } = useApp();
  const visible = stages.filter((s) => !["finalize", "abstain", "clarify"].includes(s.node));
  const current = running
    ? visible.length === 0
      ? "query_analyst"
      : NEXT_STEP[visible[visible.length - 1].node]
    : undefined;
  return (
    <ol className="space-y-1.5">
      {visible.map((s, i) => (
        <li key={i} className="flex items-center gap-2 text-sm text-zinc-600 dark:text-zinc-400">
          <Check className="size-3.5 text-brand-600" />
          <span>{t.steps[s.node] ?? s.node}</span>
          {s.latency_ms > 0 && <span className="text-xs text-zinc-400">{(s.latency_ms / 1000).toFixed(1)}s</span>}
        </li>
      ))}
      {current && (
        <li className="flex items-center gap-2 text-sm text-zinc-900 dark:text-zinc-100">
          <Loader2 className="size-3.5 animate-spin text-brand-600" />
          <span>{t.steps[current] ?? current}…</span>
        </li>
      )}
    </ol>
  );
}

export function PendingAssistant({ stages, usage }: { stages: Stage[]; usage?: MemoryUsage }) {
  const { t } = useApp();
  return (
    <div className="animate-fade-up flex gap-3">
      <LogoMark className="size-7" />
      <div className="min-w-0 flex-1 space-y-3 pt-0.5">
        <MemoryNote usage={usage} />
        <div className="rounded-xl border border-zinc-200 bg-zinc-50 p-3.5 dark:border-zinc-800 dark:bg-zinc-900">
          <div className="mb-2 flex items-center gap-2 text-sm font-medium">
            <Loader2 className="size-4 animate-spin text-brand-600" />
            {t.thinking}
          </div>
          <StageList stages={stages} running />
        </div>
      </div>
    </div>
  );
}

export function UserBubble({ message }: { message: Message }) {
  return (
    <div className="animate-fade-up flex justify-end">
      <div
        className={`max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-zinc-100 px-4 py-2.5 text-[15px] dark:bg-zinc-800 ${
          BANGLA.test(message.content) ? "bn" : ""
        }`}
      >
        {message.content}
      </div>
    </div>
  );
}

export function AssistantMessage({ message, onCite }: { message: Message; onCite: (c: Citation) => void }) {
  const { t, lang } = useApp();
  const [copied, setCopied] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const [showUncited, setShowUncited] = useState(false);
  const citations = message.meta.citations ?? [];
  const byId = new Map(citations.map((c) => [c.eid, c]));
  // Sources the answer actually cites come first; the rest of the retrieved evidence is collapsed.
  const citedIds = new Set(Array.from(message.content.matchAll(/E\d+/g), (m) => m[0]));
  const cited = citations.filter((c) => citedIds.has(c.eid));
  const uncited = citations.filter((c) => !citedIds.has(c.eid));
  const shownSources = cited.length > 0 ? cited : citations;
  const hiddenSources = cited.length > 0 ? uncited : [];
  const isBangla = BANGLA.test(message.content);
  const query = message.meta.standalone_query;

  const copy = async () => {
    await navigator.clipboard.writeText(message.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const boxClass =
    message.kind === "abstain"
      ? "rounded-xl border border-amber-200 bg-amber-50/60 p-4 dark:border-amber-900/60 dark:bg-amber-950/20"
      : message.kind === "error"
        ? "rounded-xl border border-red-200 bg-red-50/60 p-4 dark:border-red-900/60 dark:bg-red-950/20"
        : message.kind === "clarify"
          ? "rounded-xl border border-sky-200 bg-sky-50/60 p-4 dark:border-sky-900/60 dark:bg-sky-950/20"
          : "";

  return (
    <div className="animate-fade-up flex gap-3">
      <LogoMark className="size-7" />
      <div className="min-w-0 flex-1 space-y-3 pt-0.5">
        <div className="flex flex-wrap items-center gap-2">
          <DecisionBadge message={message} />
          {(message.meta.acts ?? []).map((a) => (
            <span key={a} className="rounded-full border border-zinc-200 px-2 py-0.5 text-xs text-zinc-500 dark:border-zinc-700">
              {a}
            </span>
          ))}
        </div>

        <MemoryNote usage={message.meta.memory} />

        <div className={boxClass}>
          <div
            className={`prose prose-zinc max-w-none text-[15px] dark:prose-invert prose-p:my-2 prose-ul:my-2 prose-li:my-0.5 ${
              isBangla ? "bn" : ""
            }`}
          >
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              components={{
                a: ({ href, children }) => {
                  if (href?.startsWith("#cite-")) {
                    const eid = href.slice(6);
                    const c = byId.get(eid);
                    return (
                      <button
                        type="button"
                        onClick={() => c && onCite(c)}
                        disabled={!c}
                        title={c?.law}
                        className="mx-0.5 inline-flex -translate-y-px items-center rounded-md bg-brand-50 px-1.5 align-baseline text-xs font-semibold text-brand-700 no-underline hover:bg-brand-100 disabled:opacity-50 dark:bg-brand-800/40 dark:text-brand-100 dark:hover:bg-brand-800/70"
                      >
                        {eid}
                      </button>
                    );
                  }
                  return (
                    <a href={href} target="_blank" rel="noreferrer">
                      {children}
                    </a>
                  );
                },
              }}
            >
              {linkCitations(message.content)}
            </ReactMarkdown>
          </div>
        </div>

        {citations.length > 0 && (
          <div className="space-y-1.5">
            <div className="text-xs font-medium uppercase tracking-wide text-zinc-500">{t.sources}</div>
            <div className="flex flex-wrap gap-1.5">
              {[...shownSources, ...(showUncited ? hiddenSources : [])].map((c) => (
                <button
                  key={c.eid}
                  onClick={() => onCite(c)}
                  className={`flex max-w-full items-center gap-1.5 rounded-lg border px-2.5 py-1 text-left text-xs hover:border-brand-500 hover:bg-brand-50/50 dark:hover:bg-brand-800/20 ${
                    citedIds.has(c.eid) || cited.length === 0
                      ? "border-zinc-200 dark:border-zinc-700"
                      : "border-dashed border-zinc-200 opacity-75 dark:border-zinc-700"
                  }`}
                >
                  <span className="font-semibold text-brand-700 dark:text-brand-500">{c.eid}</span>
                  <span className="truncate text-zinc-700 dark:text-zinc-300">{c.law}</span>
                </button>
              ))}
            </div>
            {officialSources(shownSources).length > 0 && (
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-0.5 text-xs">
                <span className="text-zinc-500">{t.verifyOn}:</span>
                {officialSources(shownSources).map((s) => (
                  <a
                    key={s.code}
                    href={s.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className={`inline-flex items-center gap-1 text-brand-700 hover:underline dark:text-brand-500 ${lang === "bn" ? "bn" : ""}`}
                  >
                    {lang === "bn" ? s.bn : s.en}
                    <ExternalLink className="size-3" />
                  </a>
                ))}
              </div>
            )}
            {hiddenSources.length > 0 && (
              <button
                onClick={() => setShowUncited((s) => !s)}
                className="inline-flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
              >
                {format(t.otherEvidence, { n: hiddenSources.length })}
                <ChevronDown className={`size-3.5 transition-transform ${showUncited ? "rotate-180" : ""}`} />
              </button>
            )}
          </div>
        )}

        <div className="flex items-center gap-1 text-zinc-500">
          <button
            onClick={copy}
            className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800"
          >
            {copied ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
            {copied ? t.copied : t.copy}
          </button>
          {(message.meta.stages?.length ?? 0) > 0 && (
            <button
              onClick={() => setShowSteps((s) => !s)}
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800"
            >
              {t.pipelineSteps}
              <ChevronDown className={`size-3.5 transition-transform ${showSteps ? "rotate-180" : ""}`} />
            </button>
          )}
        </div>

        {showSteps && (
          <div className="space-y-2 rounded-xl border border-zinc-200 p-3 dark:border-zinc-800">
            {query && (
              <div className="text-xs text-zinc-500">
                <span className="font-medium">{t.interpretedAs}:</span> {query}
              </div>
            )}
            <StageList stages={message.meta.stages ?? []} running={false} />
          </div>
        )}
      </div>
    </div>
  );
}
