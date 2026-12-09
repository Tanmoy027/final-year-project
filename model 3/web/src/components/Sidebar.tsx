import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { Brain, LogOut, MessageSquare, MoreHorizontal, Pencil, Search, Settings, SquarePen, Trash2 } from "lucide-react";
import { api } from "../api";
import { useApp } from "../context";
import type { Dict } from "../i18n";
import type { ConversationSummary } from "../types";
import { Logo } from "./Logo";

interface Props {
  conversations: ConversationSummary[];
  loaded: boolean;
  search: string;
  onSearch: (q: string) => void;
  onChanged: () => Promise<void>;
}

function groupByDate(items: ConversationSummary[], t: Dict) {
  const startOfToday = new Date();
  startOfToday.setHours(0, 0, 0, 0);
  const today = startOfToday.getTime() / 1000;
  const day = 86400;
  const groups: { label: string; items: ConversationSummary[] }[] = [
    { label: t.today, items: [] },
    { label: t.yesterday, items: [] },
    { label: t.previous7, items: [] },
    { label: t.previous30, items: [] },
    { label: t.older, items: [] },
  ];
  for (const c of items) {
    const ts = c.updated_at;
    const idx = ts >= today ? 0 : ts >= today - day ? 1 : ts >= today - 7 * day ? 2 : ts >= today - 30 * day ? 3 : 4;
    groups[idx].items.push(c);
  }
  return groups.filter((g) => g.items.length > 0);
}

function ConversationItem({ conv, active, onChanged }: { conv: ConversationSummary; active: boolean; onChanged: () => Promise<void> }) {
  const { t } = useApp();
  const navigate = useNavigate();
  const [menuOpen, setMenuOpen] = useState(false);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(conv.title);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => setTitle(conv.title), [conv.title]);

  useEffect(() => {
    if (!menuOpen) return;
    const close = (e: MouseEvent) => {
      if (!menuRef.current?.contains(e.target as Node)) setMenuOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [menuOpen]);

  const saveTitle = async () => {
    setEditing(false);
    const next = title.trim();
    if (next && next !== conv.title) {
      await api.renameConversation(conv.id, next);
      await onChanged();
    } else {
      setTitle(conv.title);
    }
  };

  const remove = async () => {
    setMenuOpen(false);
    if (!window.confirm(t.deleteConfirm)) return;
    await api.deleteConversation(conv.id);
    if (active) navigate("/");
    await onChanged();
  };

  if (editing) {
    return (
      <input
        autoFocus
        value={title}
        onChange={(e) => setTitle(e.target.value)}
        onBlur={saveTitle}
        onKeyDown={(e) => {
          if (e.key === "Enter") saveTitle();
          if (e.key === "Escape") {
            setTitle(conv.title);
            setEditing(false);
          }
        }}
        className="w-full rounded-md border border-brand-500 bg-white px-2.5 py-1.5 text-sm outline-none dark:bg-zinc-800"
      />
    );
  }

  return (
    <div className="group relative" ref={menuRef}>
      <Link
        to={`/c/${conv.id}`}
        className={`flex items-center rounded-md px-2.5 py-1.5 pr-8 text-sm ${
          active
            ? "bg-zinc-200/80 font-medium dark:bg-zinc-800"
            : "text-zinc-700 hover:bg-zinc-200/50 dark:text-zinc-300 dark:hover:bg-zinc-800/60"
        }`}
        title={conv.title}
      >
        <span className="truncate">{conv.title}</span>
      </Link>
      <button
        onClick={() => setMenuOpen((o) => !o)}
        className={`absolute right-1 top-1/2 -translate-y-1/2 rounded p-1 text-zinc-500 hover:bg-zinc-300/60 dark:hover:bg-zinc-700 ${
          menuOpen || active ? "opacity-100" : "opacity-0 group-hover:opacity-100"
        }`}
        aria-label="Chat options"
      >
        <MoreHorizontal className="size-4" />
      </button>
      {menuOpen && (
        <div className="animate-fade-up absolute right-0 top-8 z-20 w-40 rounded-lg border border-zinc-200 bg-white p-1 shadow-lg dark:border-zinc-700 dark:bg-zinc-800">
          <button
            onClick={() => {
              setMenuOpen(false);
              setEditing(true);
            }}
            className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-700"
          >
            <Pencil className="size-3.5" /> {t.rename}
          </button>
          <button
            onClick={remove}
            className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-sm text-red-600 hover:bg-red-50 dark:text-red-400 dark:hover:bg-red-950/40"
          >
            <Trash2 className="size-3.5" /> {t.delete}
          </button>
        </div>
      )}
    </div>
  );
}

export default function Sidebar({ conversations, loaded, search, onSearch, onChanged }: Props) {
  const { t, user, signOut } = useApp();
  const activeId = useLocation().pathname.match(/^\/c\/([^/]+)/)?.[1];
  const [userMenu, setUserMenu] = useState(false);
  const userMenuRef = useRef<HTMLDivElement>(null);
  const groups = groupByDate(conversations, t);

  useEffect(() => {
    if (!userMenu) return;
    const close = (e: MouseEvent) => {
      if (!userMenuRef.current?.contains(e.target as Node)) setUserMenu(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [userMenu]);

  return (
    <div className="flex h-full w-full flex-col">
      <div className="flex items-center justify-between px-3 pb-2 pt-3">
        <Link to="/">
          <Logo />
        </Link>
      </div>

      <div className="space-y-2 px-3">
        <Link
          to="/"
          className="flex items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 text-sm font-medium shadow-sm hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-800 dark:hover:bg-zinc-700"
        >
          <SquarePen className="size-4" /> {t.newChat}
        </Link>
        <div className="relative">
          <Search className="absolute left-2.5 top-1/2 size-4 -translate-y-1/2 text-zinc-400" />
          <input
            value={search}
            onChange={(e) => onSearch(e.target.value)}
            placeholder={t.search}
            className="w-full rounded-lg bg-zinc-200/60 py-1.5 pl-8 pr-2.5 text-sm outline-none placeholder:text-zinc-500 focus:ring-2 focus:ring-brand-500/40 dark:bg-zinc-800"
          />
        </div>
      </div>

      <nav className="scrollbar-thin mt-3 flex-1 space-y-4 overflow-y-auto px-2 pb-3">
        {loaded && groups.length === 0 && (
          <div className="flex flex-col items-center gap-2 px-3 pt-8 text-center text-sm text-zinc-500">
            <MessageSquare className="size-5" />
            {search ? t.noMatches : t.noChats}
          </div>
        )}
        {groups.map((g) => (
          <div key={g.label}>
            <div className="px-2.5 pb-1 text-xs font-medium text-zinc-500">{g.label}</div>
            <div className="space-y-0.5">
              {g.items.map((c) => (
                <ConversationItem key={c.id} conv={c} active={c.id === activeId} onChanged={onChanged} />
              ))}
            </div>
          </div>
        ))}
      </nav>

      <div className="relative border-t border-zinc-200 p-2 dark:border-zinc-800" ref={userMenuRef}>
        {userMenu && (
          <div className="animate-fade-up absolute bottom-full left-2 right-2 mb-1 rounded-lg border border-zinc-200 bg-white p-1 shadow-lg dark:border-zinc-700 dark:bg-zinc-800">
            <div className="truncate px-2.5 py-1.5 text-xs text-zinc-500">{user?.email}</div>
            <Link
              to="/memory"
              onClick={() => setUserMenu(false)}
              className="flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-700"
            >
              <Brain className="size-4" /> {t.memory}
            </Link>
            <Link
              to="/settings"
              onClick={() => setUserMenu(false)}
              className="flex items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-700"
            >
              <Settings className="size-4" /> {t.settings}
            </Link>
            <button
              onClick={signOut}
              className="flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-sm hover:bg-zinc-100 dark:hover:bg-zinc-700"
            >
              <LogOut className="size-4" /> {t.signOut}
            </button>
          </div>
        )}
        <button
          onClick={() => setUserMenu((o) => !o)}
          className="flex w-full items-center gap-2.5 rounded-lg px-2 py-1.5 text-left hover:bg-zinc-200/60 dark:hover:bg-zinc-800"
        >
          <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-brand-600 text-sm font-semibold text-white">
            {user?.name.slice(0, 1).toUpperCase()}
          </div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-sm font-medium">{user?.name}</div>
          </div>
        </button>
      </div>
    </div>
  );
}
