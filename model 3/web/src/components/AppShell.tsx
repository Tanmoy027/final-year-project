import { useCallback, useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { Menu } from "lucide-react";
import { api } from "../api";
import type { ConversationSummary } from "../types";
import Sidebar from "./Sidebar";
import { Logo } from "./Logo";

export interface ShellContext {
  conversations: ConversationSummary[];
  refreshConversations: () => Promise<void>;
}

export default function AppShell() {
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [search, setSearch] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();

  const refreshConversations = useCallback(async () => {
    try {
      setConversations(await api.conversations(search.trim() || undefined));
    } finally {
      setLoaded(true);
    }
  }, [search]);

  useEffect(() => {
    const timer = setTimeout(refreshConversations, search ? 250 : 0);
    return () => clearTimeout(timer);
  }, [refreshConversations, search]);

  useEffect(() => setMobileOpen(false), [location.pathname]);

  return (
    <div className="flex h-full overflow-hidden">
      {/* Desktop sidebar */}
      <aside className="hidden w-[272px] shrink-0 border-r border-zinc-200 bg-zinc-50 md:flex dark:border-zinc-800 dark:bg-zinc-900">
        <Sidebar
          conversations={conversations}
          loaded={loaded}
          search={search}
          onSearch={setSearch}
          onChanged={refreshConversations}
        />
      </aside>

      {/* Mobile sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 md:hidden">
          <div className="absolute inset-0 bg-black/40" onClick={() => setMobileOpen(false)} />
          <aside className="animate-fade-up absolute inset-y-0 left-0 flex w-[280px] bg-zinc-50 shadow-xl dark:bg-zinc-900">
            <Sidebar
              conversations={conversations}
              loaded={loaded}
              search={search}
              onSearch={setSearch}
              onChanged={refreshConversations}
            />
          </aside>
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 items-center gap-3 border-b border-zinc-200 px-3 md:hidden dark:border-zinc-800">
          <button
            className="rounded-md p-1.5 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            onClick={() => setMobileOpen(true)}
            aria-label="Open menu"
          >
            <Menu className="size-5" />
          </button>
          <Logo />
        </header>
        <Outlet context={{ conversations, refreshConversations } satisfies ShellContext} />
      </main>
    </div>
  );
}
