import type { ConversationDetail, ConversationSummary, MemoryItem, User } from "./types";

const TOKEN_KEY = "bdlegal_token";

export const tokenStore = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

let onUnauthorized: () => void = () => {};
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = {};
  const token = tokenStore.get();
  if (token) headers.Authorization = `Bearer ${token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let res: Response;
  try {
    res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  } catch {
    throw new ApiError(0, "Cannot reach the server. Is the backend running?");
  }
  if (res.status === 401 && token) onUnauthorized();
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  register: (email: string, name: string, password: string) =>
    request<{ token: string; user: User }>("POST", "/api/auth/register", { email, name, password }),
  login: (email: string, password: string) =>
    request<{ token: string; user: User }>("POST", "/api/auth/login", { email, password }),
  me: () => request<User>("GET", "/api/auth/me"),
  updateMe: (patch: Partial<Pick<User, "name" | "save_memories" | "reference_past_chats">>) =>
    request<User>("PATCH", "/api/me", patch),

  conversations: (q?: string) =>
    request<ConversationSummary[]>("GET", `/api/conversations${q ? `?q=${encodeURIComponent(q)}` : ""}`),
  conversation: (id: string) => request<ConversationDetail>("GET", `/api/conversations/${id}`),
  renameConversation: (id: string, title: string) =>
    request<{ ok: boolean }>("PATCH", `/api/conversations/${id}`, { title }),
  deleteConversation: (id: string) => request<{ ok: boolean }>("DELETE", `/api/conversations/${id}`),

  memories: () => request<MemoryItem[]>("GET", "/api/memories"),
  addMemory: (content: string) => request<MemoryItem>("POST", "/api/memories", { content }),
  editMemory: (id: string, content: string) => request<{ ok: boolean }>("PATCH", `/api/memories/${id}`, { content }),
  deleteMemory: (id: string) => request<{ ok: boolean }>("DELETE", `/api/memories/${id}`),
  clearMemories: () => request<{ deleted: number }>("DELETE", "/api/memories"),
};

export type ChatEvent =
  | { event: "conversation"; data: { id: string; title: string; created: boolean; user_message: import("./types").Message } }
  | { event: "memory"; data: import("./types").MemoryUsage }
  | { event: "stage"; data: import("./types").Stage }
  | { event: "message"; data: import("./types").Message }
  | { event: "title"; data: { id: string; title: string } }
  | { event: "done"; data: { id: string } };

/** Send a chat message and receive Server-Sent Events as they arrive. */
export async function streamChat(
  content: string,
  conversationId: string | undefined,
  onEvent: (e: ChatEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const token = tokenStore.get();
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify({ content, conversation_id: conversationId ?? null }),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "Cannot reach the server. Is the backend running?");
  }
  if (res.status === 401) onUnauthorized();
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, String(detail));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let split: number;
    while ((split = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, split);
      buffer = buffer.slice(split + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7).trim();
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) onEvent({ event, data: JSON.parse(data) } as ChatEvent);
    }
  }
}
