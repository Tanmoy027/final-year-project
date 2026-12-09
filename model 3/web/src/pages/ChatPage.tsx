import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useOutletContext, useParams } from "react-router-dom";
import { AlertCircle, Loader2 } from "lucide-react";
import { api, ApiError, streamChat } from "../api";
import { useApp } from "../context";
import { format } from "../i18n";
import type { Citation, MemoryUsage, Message, Stage } from "../types";
import type { ShellContext } from "../components/AppShell";
import Composer from "../components/Composer";
import CitationDrawer from "../components/CitationDrawer";
import { AssistantMessage, PendingAssistant, UserBubble } from "../components/MessageView";
import { LogoMark } from "../components/Logo";

interface Pending {
  stages: Stage[];
  usage?: MemoryUsage;
}

export default function ChatPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { refreshConversations } = useOutletContext<ShellContext>();
  const { t, user } = useApp();

  const [messages, setMessages] = useState<Message[]>([]);
  const [loading, setLoading] = useState(false);
  const [notFound, setNotFound] = useState(false);
  const [pending, setPending] = useState<Pending | null>(null);
  const [error, setError] = useState("");
  const [citation, setCitation] = useState<Citation | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const streamingIdRef = useRef<string | null>(null); // conversation the open stream belongs to
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  // Load the conversation when the URL changes (but not when we just created it ourselves).
  useEffect(() => {
    setCitation(null);
    setError("");
    setNotFound(false);
    if (id && streamingIdRef.current === id) return;
    abortRef.current?.abort();
    abortRef.current = null;
    streamingIdRef.current = null;
    setPending(null);
    if (!id) {
      setMessages([]);
      return;
    }
    let cancelled = false;
    setLoading(true);
    api
      .conversation(id)
      .then((c) => !cancelled && setMessages(c.messages))
      .catch((e: ApiError) => {
        if (cancelled) return;
        if (e.status === 404) setNotFound(true);
        else setError(e.message);
      })
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [id]);

  // Keep the view pinned to the newest message unless the user scrolled up.
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottom.current) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [messages, pending]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const send = useCallback(
    async (content: string) => {
      setError("");
      stickToBottom.current = true;
      const tempId = `temp-${Date.now()}`;
      const optimistic: Message = {
        id: tempId,
        conversation_id: id ?? "",
        role: "user",
        content,
        kind: "text",
        meta: {},
        created_at: Date.now() / 1000,
      };
      setMessages((m) => [...m, optimistic]);
      setPending({ stages: [] });

      const controller = new AbortController();
      abortRef.current = controller;
      streamingIdRef.current = id ?? null;

      try {
        await streamChat(
          content,
          id,
          (e) => {
            switch (e.event) {
              case "conversation":
                streamingIdRef.current = e.data.id;
                setMessages((m) => m.map((x) => (x.id === tempId ? e.data.user_message : x)));
                if (e.data.created) {
                  navigate(`/c/${e.data.id}`);
                  refreshConversations();
                }
                break;
              case "memory":
                setPending((p) => (p ? { ...p, usage: e.data } : p));
                break;
              case "stage":
                setPending((p) => (p ? { ...p, stages: [...p.stages, e.data] } : p));
                break;
              case "message":
                setPending(null);
                setMessages((m) => [...m, e.data]);
                break;
              case "title":
                refreshConversations();
                break;
              case "done":
                refreshConversations();
                break;
            }
          },
          controller.signal,
        );
      } catch (err) {
        if ((err as Error).name === "AbortError") {
          setError(t.stopped);
        } else {
          setError((err as Error).message);
          setMessages((m) => m.filter((x) => x.id !== tempId));
        }
      } finally {
        setPending(null);
        if (abortRef.current === controller) abortRef.current = null;
      }
    },
    [id, navigate, refreshConversations, t.stopped],
  );

  const stop = () => abortRef.current?.abort();
  const busy = pending !== null;
  const empty = !id && messages.length === 0 && !busy;

  if (notFound) {
    return (
      <div className="flex flex-1 flex-col items-center justify-center gap-3 p-6 text-center text-zinc-500">
        <AlertCircle className="size-6" />
        <p>This chat does not exist or was deleted.</p>
        <button onClick={() => navigate("/")} className="text-sm font-medium text-brand-700 hover:underline">
          {t.newChat}
        </button>
      </div>
    );
  }

  return (
    <div className="relative flex min-h-0 flex-1 flex-col">
      <div
        ref={scrollRef}
        onScroll={(e) => {
          const el = e.currentTarget;
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 120;
        }}
        className="scrollbar-thin flex-1 overflow-y-auto"
      >
        {empty ? (
          <div className="mx-auto flex h-full max-w-3xl flex-col items-center justify-center px-4 pb-8 text-center">
            <LogoMark className="mb-5 size-12" />
            <h1 className="text-2xl font-semibold sm:text-3xl">
              {user ? format(t.greetingName, { name: user.name.split(" ")[0] }) : t.greeting}
            </h1>
            <p className="mt-1 text-lg text-zinc-500">{t.greeting}</p>
            <p className="mt-4 max-w-xl text-sm text-zinc-500">{t.emptyHint}</p>
            <div className="mt-8 grid w-full gap-2 sm:grid-cols-2">
              {t.examples.map((ex) => (
                <button
                  key={ex}
                  onClick={() => send(ex)}
                  className="rounded-xl border border-zinc-200 px-4 py-3 text-left text-sm text-zinc-700 hover:border-brand-500 hover:bg-brand-50/40 dark:border-zinc-800 dark:text-zinc-300 dark:hover:bg-brand-800/10"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="mx-auto w-full max-w-3xl space-y-6 px-4 py-6">
            {loading && (
              <div className="flex justify-center py-10 text-zinc-400">
                <Loader2 className="size-5 animate-spin" />
              </div>
            )}
            {messages.map((m) =>
              m.role === "user" ? (
                <UserBubble key={m.id} message={m} />
              ) : (
                <AssistantMessage key={m.id} message={m} onCite={setCitation} />
              ),
            )}
            {pending && <PendingAssistant stages={pending.stages} usage={pending.usage} />}
            {error && (
              <div className="flex items-center gap-2 rounded-lg bg-zinc-100 px-3 py-2 text-sm text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
                <AlertCircle className="size-4 shrink-0" />
                {error}
              </div>
            )}
          </div>
        )}
      </div>

      <Composer onSend={send} onStop={stop} busy={busy} autoFocus={!id} />
      <CitationDrawer citation={citation} onClose={() => setCitation(null)} />
    </div>
  );
}
