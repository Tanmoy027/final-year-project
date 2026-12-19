export interface User {
  id: string;
  email: string;
  name: string;
  save_memories: boolean;
  reference_past_chats: boolean;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: number;
  updated_at: number;
}

export interface Citation {
  eid: string;
  law: string;
  law_bn?: string;
  text_snippet?: string;
  text_orig?: string;
  text_trans?: string;
  orig_lang?: string;
  translation_risk?: number;
  act_code?: string;
  source_url?: string | null;
}

export interface Stage {
  node: string;
  latency_ms: number;
}

export interface MemoryUsage {
  history_messages: number;
  used_summary: boolean;
  user_memories: number;
  past_chats: { id: string; title: string }[];
}

export type MessageKind = "text" | "answer" | "abstain" | "clarify" | "error";

export interface MessageMeta {
  decision?: string;
  citations?: Citation[];
  trust_score?: number | null;
  standalone_query?: string | null;
  lang?: string | null;
  acts?: string[];
  stages?: Stage[];
  memory?: MemoryUsage;
}

export interface Message {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  kind: MessageKind;
  meta: MessageMeta;
  created_at: number;
}

export interface ConversationDetail extends ConversationSummary {
  messages: Message[];
}

export interface MemoryItem {
  id: string;
  content: string;
  source: "auto" | "manual";
  source_conversation_id: string | null;
  created_at: number;
}
