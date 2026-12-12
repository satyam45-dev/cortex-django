// Typed client for the Go API: JSON in/out, errors as {"error": "..."}.

import { isPublicPath } from "./publicPaths";
import type {
  AgentAction,
  ChatResponse,
  ConnectionsInfo,
  ConnectionSourceStatus,
  Conversation,
  DocumentDetail,
  DocumentsQuery,
  DocumentsResponse,
  LLMKeyInfo,
  Me,
  Message,
  RefreshResponse,
  RunResponse,
  SourceName,
  Trace,
} from "./types";

export const API_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8080"
).replace(/\/+$/, "");

// ApiRequestError carries the server's message and status; retryAfterSeconds is set on 429s.
export class ApiRequestError extends Error {
  readonly status: number;
  readonly retryAfterSeconds: number | null;

  constructor(
    status: number,
    message: string,
    retryAfterSeconds: number | null = null,
  ) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

// Central auth routing: 401 -> login, 409 llm_key_required / no_sources_connected
// -> setup. Injectable for tests; defaults are hard navigations.
export type AuthRouting = {
  onUnauthorized: () => void;
  onLLMKeyRequired: () => void;
  onNoSourcesConnected: () => void;
};

let routing: AuthRouting = {
  onUnauthorized: () => {
    if (typeof window !== "undefined" && !isPublicPath(window.location.pathname))
      window.location.assign("/login");
  },
  onLLMKeyRequired: () => {
    if (typeof window !== "undefined")
      window.location.assign("/settings?reason=llm_key_required");
  },
  onNoSourcesConnected: () => {
    if (typeof window !== "undefined")
      window.location.assign("/connections?reason=no_sources_connected");
  },
};

// setAuthRouting replaces the routing handlers and returns the previous ones.
export function setAuthRouting(next: AuthRouting): AuthRouting {
  const prev = routing;
  routing = next;
  return prev;
}

// Paths whose 401 is expected (signed-out probe, wrong password), not a lost session.
const authProbePaths = new Set([
  "/api/auth/me",
  "/api/auth/password/login",
  "/api/auth/password/link",
  "/api/auth/password/set",
]);

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    // The session cookie lives on the API origin, so send it cross-origin.
    res = await fetch(`${API_URL}${path}`, { credentials: "include", ...init });
  } catch {
    throw new ApiRequestError(0, "cannot reach the API server");
  }
  if (!res.ok) {
    let message = `request failed (${res.status})`;
    let retryAfterSeconds: number | null = null;
    try {
      const body = (await res.json()) as {
        error?: string;
        retry_after_seconds?: number;
      };
      if (body.error) message = body.error;
      if (typeof body.retry_after_seconds === "number")
        retryAfterSeconds = body.retry_after_seconds;
    } catch {
      // Non-JSON error body; the status-derived message stands.
    }
    if (res.status === 401 && !authProbePaths.has(path)) {
      routing.onUnauthorized();
    }
    if (res.status === 409 && message === "llm_key_required") {
      routing.onLLMKeyRequired();
    }
    if (res.status === 409 && message === "no_sources_connected") {
      routing.onNoSourcesConnected();
    }
    // Still throw so in-flight callers settle during navigation.
    throw new ApiRequestError(res.status, message, retryAfterSeconds);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

// POST /api/chat: queues an agent run. Omitting sources searches all of them.
export function sendChat(
  message: string,
  conversationId?: string,
  sources?: SourceName[],
): Promise<ChatResponse> {
  return request<ChatResponse>("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ...(conversationId && { conversation_id: conversationId }),
      message,
      ...(sources && { sources }),
    }),
  });
}

// GET /api/runs/{id}
export function getRun(runId: string): Promise<RunResponse> {
  return request<RunResponse>(`/api/runs/${runId}`);
}

// GET /api/runs/{id}/trace
export function getTrace(runId: string): Promise<Trace> {
  return request<Trace>(`/api/runs/${runId}/trace`);
}

// GET /api/conversations, newest-updated first.
export function listConversations(): Promise<Conversation[]> {
  return request<Conversation[]>("/api/conversations");
}

// GET /api/conversations/{id}/messages
export function listMessages(conversationId: string): Promise<Message[]> {
  return request<Message[]>(`/api/conversations/${conversationId}/messages`);
}

// SSE stream URL; open with EventSource withCredentials (cookie auth).
export function runEventsUrl(runId: string): string {
  return `${API_URL}/api/runs/${runId}/events`;
}

// GET /api/auth/me
export function getMe(): Promise<Me> {
  return request<Me>("/api/auth/me");
}

// POST /api/auth/logout
export function logout(): Promise<void> {
  return request<void>("/api/auth/logout", { method: "POST" });
}

// Top-level navigation target for "Continue with Google".
export function googleLoginUrl(): string {
  return `${API_URL}/api/auth/google/login`;
}

function postAuth(path: string, body: object): Promise<void> {
  return request<void>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

// Signs in with an email and password; the session cookie comes back set.
export function passwordLogin(email: string, password: string): Promise<void> {
  return postAuth("/api/auth/password/login", { email, password });
}

// Mails a one-hour set-password link (new account or reset).
export function requestPasswordLink(email: string): Promise<void> {
  return postAuth("/api/auth/password/link", { email });
}

// Spends a mailed link: sets the password and signs in.
export function setPassword(token: string, password: string): Promise<void> {
  return postAuth("/api/auth/password/set", { token, password });
}

// GET /api/settings/llm-key; 404 if none.
export function getLLMKey(): Promise<LLMKeyInfo> {
  return request<LLMKeyInfo>("/api/settings/llm-key");
}

// PUT /api/settings/llm-key: validated live; 422 carries the provider's reason.
export function putLLMKey(provider: string, key: string): Promise<LLMKeyInfo> {
  return request<LLMKeyInfo>("/api/settings/llm-key", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ provider, key }),
  });
}

// DELETE /api/settings/llm-key
export function deleteLLMKey(): Promise<void> {
  return request<void>("/api/settings/llm-key", { method: "DELETE" });
}

// GET /api/connections
export function getConnections(): Promise<ConnectionsInfo> {
  return request<ConnectionsInfo>("/api/connections");
}

// PUT /api/connections/jira: validated live; 422 carries Atlassian's reason.
export function putJiraConnection(
  baseUrl: string,
  email: string,
  apiToken: string,
): Promise<ConnectionSourceStatus> {
  return request<ConnectionSourceStatus>("/api/connections/jira", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ base_url: baseUrl, email, api_token: apiToken }),
  });
}

// PUT /api/connections/notion: validated live; 422 carries Notion's reason.
export function putNotionConnection(
  token: string,
): Promise<ConnectionSourceStatus> {
  return request<ConnectionSourceStatus>("/api/connections/notion", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token }),
  });
}

// DELETE /api/connections/{source}
export function deleteConnection(source: SourceName): Promise<void> {
  return request<void>(`/api/connections/${source}`, { method: "DELETE" });
}

// PUT /api/connections/mode: toggles the demo workspace.
export function putConnectionsMode(
  useDemoWorkspace: boolean,
): Promise<ConnectionsInfo> {
  return request<ConnectionsInfo>("/api/connections/mode", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ use_demo_workspace: useDemoWorkspace }),
  });
}

// Top-level navigation target for "Connect Gmail". withWrites adds the send
// scope, which needs Google's consent screen.
export function gmailConnectUrl(withWrites = false): string {
  const qs = withWrites ? "?writes=1" : "";
  return `${API_URL}/api/connections/gmail/connect${qs}`;
}

// oauthConnectUrl starts the Jira/Notion OAuth flow, returning to /connections.
export function oauthConnectUrl(source: "jira" | "notion"): string {
  return `${API_URL}/api/connections/${source}/connect`;
}

// PUT /api/connections/{source}/writes. Enabling Gmail answers 409: use
// gmailConnectUrl(true) instead.
export function putConnectionWrites(
  source: SourceName,
  enabled: boolean,
): Promise<ConnectionsInfo> {
  return request<ConnectionsInfo>(`/api/connections/${source}/writes`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
}

// GET /api/actions, newest first.
export function listActions(limit?: number): Promise<AgentAction[]> {
  const qs = limit === undefined ? "" : `?limit=${limit}`;
  return request<{ actions: AgentAction[] }>(`/api/actions${qs}`).then(
    (body) => body.actions ?? [],
  );
}

// POST /api/actions/{id}/approve. Omit finalPayload to execute the proposal
// unchanged, avoiding a lossy JSON round trip.
export function approveAction(
  id: string,
  finalPayload?: unknown,
): Promise<AgentAction> {
  return request<AgentAction>(`/api/actions/${id}/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(
      finalPayload === undefined ? {} : { final_payload: finalPayload },
    ),
  });
}

// POST /api/actions/{id}/reject. The reason is what the agent sees on resume.
export function rejectAction(id: string, reason: string): Promise<AgentAction> {
  return request<AgentAction>(`/api/actions/${id}/reject`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reason }),
  });
}

// GET /api/documents
export function listDocuments(
  query: DocumentsQuery = {},
): Promise<DocumentsResponse> {
  const params = new URLSearchParams();
  if (query.source) params.set("source", query.source);
  if (query.q) params.set("q", query.q);
  if (query.limit !== undefined) params.set("limit", String(query.limit));
  if (query.offset !== undefined) params.set("offset", String(query.offset));
  const qs = params.toString();
  return request<DocumentsResponse>(`/api/documents${qs ? `?${qs}` : ""}`);
}

// GET /api/documents/{id}
export function getDocument(id: string): Promise<DocumentDetail> {
  return request<DocumentDetail>(`/api/documents/${id}`);
}

// POST /api/documents/refresh; a 429 carries retryAfterSeconds.
export function refreshDocuments(): Promise<RefreshResponse> {
  return request<RefreshResponse>("/api/documents/refresh", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: "{}",
  });
}
