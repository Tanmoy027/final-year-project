import { useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, Brain, Check, Loader2, Pencil, Plus, Trash2, X } from "lucide-react";
import { api } from "../api";
import { useApp } from "../context";
import type { MemoryItem } from "../types";
import Toggle from "../components/Toggle";

function MemoryRow({ item, onChanged }: { item: MemoryItem; onChanged: () => void }) {
  const { t } = useApp();
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(item.content);

  const save = async () => {
    const next = value.trim();
    if (next && next !== item.content) {
      await api.editMemory(item.id, next);
      onChanged();
    }
    setEditing(false);
  };

  return (
    <li className="group flex items-start gap-3 px-4 py-3">
      <Brain className="mt-0.5 size-4 shrink-0 text-brand-600" />
      {editing ? (
        <div className="flex flex-1 items-center gap-2">
          <input
            autoFocus
            value={value}
            maxLength={200}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") save();
              if (e.key === "Escape") setEditing(false);
            }}
            className="flex-1 rounded-md border border-brand-500 bg-white px-2 py-1 text-sm outline-none dark:bg-zinc-800"
          />
          <button onClick={save} className="rounded p-1 hover:bg-zinc-100 dark:hover:bg-zinc-800" aria-label={t.save}>
            <Check className="size-4" />
          </button>
          <button
            onClick={() => {
              setValue(item.content);
              setEditing(false);
            }}
            className="rounded p-1 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            aria-label={t.cancel}
          >
            <X className="size-4" />
          </button>
        </div>
      ) : (
        <>
          <div className="min-w-0 flex-1">
            <div className="text-sm">{item.content}</div>
            <div className="text-xs text-zinc-500">
              {item.source === "manual" ? t.manual : t.auto} · {new Date(item.created_at * 1000).toLocaleDateString()}
            </div>
          </div>
          <div className="flex gap-1 opacity-100 sm:opacity-0 sm:group-hover:opacity-100">
            <button
              onClick={() => setEditing(true)}
              className="rounded p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
              aria-label={t.edit}
            >
              <Pencil className="size-3.5" />
            </button>
            <button
              onClick={async () => {
                await api.deleteMemory(item.id);
                onChanged();
              }}
              className="rounded p-1.5 text-zinc-500 hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/40"
              aria-label={t.delete}
            >
              <Trash2 className="size-3.5" />
            </button>
          </div>
        </>
      )}
    </li>
  );
}

export default function MemoryPage() {
  const { t, user, setUser } = useApp();
  const [items, setItems] = useState<MemoryItem[] | null>(null);
  const [draft, setDraft] = useState("");

  const load = () => api.memories().then(setItems);
  useEffect(() => {
    load();
  }, []);

  const add = async (e: FormEvent) => {
    e.preventDefault();
    const value = draft.trim();
    if (!value) return;
    await api.addMemory(value);
    setDraft("");
    load();
  };

  const toggle = async (key: "save_memories" | "reference_past_chats", value: boolean) => {
    setUser(await api.updateMe({ [key]: value }));
  };

  return (
    <div className="scrollbar-thin flex-1 overflow-y-auto">
      <div className="mx-auto max-w-2xl space-y-6 px-4 py-8">
        <Link to="/" className="inline-flex items-center gap-1.5 text-sm text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100">
          <ArrowLeft className="size-4" /> {t.back}
        </Link>
        <div>
          <h1 className="text-2xl font-semibold">{t.memoryTitle}</h1>
          <p className="mt-2 text-sm text-zinc-600 dark:text-zinc-400">{t.memoryIntro}</p>
        </div>

        <div className="divide-y divide-zinc-200 rounded-xl border border-zinc-200 dark:divide-zinc-800 dark:border-zinc-800">
          <div className="flex items-center justify-between gap-4 p-4">
            <div>
              <div className="text-sm font-medium">{t.saveMemories}</div>
              <div className="text-xs text-zinc-500">{t.saveMemoriesHint}</div>
            </div>
            <Toggle checked={!!user?.save_memories} onChange={(v) => toggle("save_memories", v)} label={t.saveMemories} />
          </div>
          <div className="flex items-center justify-between gap-4 p-4">
            <div>
              <div className="text-sm font-medium">{t.referencePast}</div>
              <div className="text-xs text-zinc-500">{t.referencePastHint}</div>
            </div>
            <Toggle
              checked={!!user?.reference_past_chats}
              onChange={(v) => toggle("reference_past_chats", v)}
              label={t.referencePast}
            />
          </div>
        </div>

        <form onSubmit={add} className="flex gap-2">
          <input
            value={draft}
            maxLength={200}
            onChange={(e) => setDraft(e.target.value)}
            placeholder={t.addMemoryPlaceholder}
            aria-label={t.addMemory}
            className="flex-1 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm outline-none focus:border-brand-500 focus:ring-2 focus:ring-brand-500/30 dark:border-zinc-700 dark:bg-zinc-900"
          />
          <button
            disabled={!draft.trim()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-brand-700 px-3 py-2 text-sm font-medium text-white hover:bg-brand-800 disabled:opacity-50"
          >
            <Plus className="size-4" /> {t.add}
          </button>
        </form>

        <div className="rounded-xl border border-zinc-200 dark:border-zinc-800">
          {items === null ? (
            <div className="flex justify-center p-6 text-zinc-400">
              <Loader2 className="size-5 animate-spin" />
            </div>
          ) : items.length === 0 ? (
            <div className="p-6 text-center text-sm text-zinc-500">{t.noMemories}</div>
          ) : (
            <ul className="divide-y divide-zinc-200 dark:divide-zinc-800">
              {items.map((m) => (
                <MemoryRow key={m.id} item={m} onChanged={load} />
              ))}
            </ul>
          )}
        </div>

        {items && items.length > 0 && (
          <button
            onClick={async () => {
              if (!window.confirm(t.clearConfirm)) return;
              await api.clearMemories();
              load();
            }}
            className="text-sm font-medium text-red-600 hover:underline dark:text-red-400"
          >
            {t.clearAll}
          </button>
        )}
      </div>
    </div>
  );
}
