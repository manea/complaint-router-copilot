import type {
  BlindStudyGradeListResponse,
  BlindStudyGradeRequest,
  BlindStudyGradeResponse,
  BlindTwitterAnnotateRequest,
  BlindTwitterAnnotateResponse,
  BlindTwitterListResponse,
  ClientSummary,
  DraftCheckResponse,
  DraftResponse,
  HealthResponse,
  ReviewDecisionRequest,
  SendDraftRequest,
  SendDraftResponse,
  StudyAdminSummary,
  StudyBlindedExportRow,
  StudyItemOut,
  StudySessionCreate,
  StudySessionStatus,
  StudySubmitRequest,
  TicketCreate,
  TicketDetail,
  TicketStatus,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE ?? "/api").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  offendingFields: string[];

  constructor(message: string, status: number, offendingFields: string[] = []) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.offendingFields = offendingFields;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (init?.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers,
  });

  if (!response.ok) {
    let message = `Request failed with HTTP ${response.status}`;
    let offendingFields: string[] = [];
    try {
      const body = (await response.json()) as Record<string, unknown>;
      if (typeof body.message === "string") {
        message = body.message;
      } else if (typeof body.detail === "string") {
        message = body.detail;
      } else if (body.detail && typeof body.detail === "object") {
        const nested = body.detail as Record<string, unknown>;
        if (typeof nested.message === "string") {
          message = nested.message;
        }
        if (Array.isArray(nested.offending_fields)) {
          offendingFields = nested.offending_fields.map(String);
        }
      }
      if (Array.isArray(body.offending_fields)) {
        offendingFields = body.offending_fields.map(String);
      }
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new ApiError(message, response.status, offendingFields);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchClients(): Promise<ClientSummary[]> {
  return requestJson<ClientSummary[]>("/clients");
}

export interface ListTicketsParams {
  client_id?: string;
  queue?: string;
  status?: TicketStatus;
  needs_review?: boolean;
}

export function listTickets(params: ListTicketsParams = {}): Promise<TicketDetail[]> {
  const query = new URLSearchParams();
  if (params.client_id) query.set("client_id", params.client_id);
  if (params.queue) query.set("queue", params.queue);
  if (params.status) query.set("status", params.status);
  if (params.needs_review !== undefined) query.set("needs_review", String(params.needs_review));
  const qs = query.toString();
  return requestJson<TicketDetail[]>(`/tickets${qs ? `?${qs}` : ""}`);
}

export function createTicket(payload: TicketCreate): Promise<TicketDetail> {
  return requestJson<TicketDetail>("/tickets", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function generateDraft(ticketId: string): Promise<DraftResponse> {
  return requestJson<DraftResponse>(`/tickets/${encodeURIComponent(ticketId)}/draft`, {
    method: "POST",
  });
}

export function checkDraft(
  ticketId: string,
  draftText: string,
  signal?: AbortSignal,
): Promise<DraftCheckResponse> {
  return requestJson<DraftCheckResponse>(`/tickets/${encodeURIComponent(ticketId)}/check`, {
    method: "POST",
    body: JSON.stringify({ draft_text: draftText }),
    signal,
  });
}

export function sendDraft(
  ticketId: string,
  payload: SendDraftRequest,
): Promise<SendDraftResponse> {
  return requestJson<SendDraftResponse>(`/tickets/${encodeURIComponent(ticketId)}/send`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function reviewTicket(
  ticketId: string,
  payload: ReviewDecisionRequest,
): Promise<TicketDetail> {
  return requestJson<TicketDetail>(`/tickets/${encodeURIComponent(ticketId)}/review`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startStudySession(payload: StudySessionCreate): Promise<StudySessionStatus> {
  return requestJson<StudySessionStatus>("/study/sessions", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchNextStudyItem(sessionId: string): Promise<StudyItemOut | null> {
  return requestJson<StudyItemOut | null>(
    `/study/sessions/${encodeURIComponent(sessionId)}/next`,
  );
}

export function submitStudyItem(
  sessionId: string,
  payload: StudySubmitRequest,
): Promise<StudySessionStatus> {
  return requestJson<StudySessionStatus>(
    `/study/sessions/${encodeURIComponent(sessionId)}/submit`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
  );
}

export function exportBlindedStudy(sessionId: string): Promise<StudyBlindedExportRow[]> {
  return requestJson<StudyBlindedExportRow[]>(
    `/study/sessions/${encodeURIComponent(sessionId)}/export`,
  );
}

export function listBlindStudyItems(graderId: string): Promise<BlindStudyGradeListResponse> {
  return requestJson<BlindStudyGradeListResponse>(
    `/grade/study/items?grader_id=${encodeURIComponent(graderId)}`,
  );
}

export function submitBlindStudyGrade(
  payload: BlindStudyGradeRequest,
): Promise<BlindStudyGradeResponse> {
  return requestJson<BlindStudyGradeResponse>("/grade/study", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listBlindTwitterItems(annotatorId: string): Promise<BlindTwitterListResponse> {
  return requestJson<BlindTwitterListResponse>(
    `/grade/twitter/items?annotator_id=${encodeURIComponent(annotatorId)}`,
  );
}

export function submitBlindTwitterAnnotation(
  payload: BlindTwitterAnnotateRequest,
): Promise<BlindTwitterAnnotateResponse> {
  return requestJson<BlindTwitterAnnotateResponse>("/grade/twitter", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getStudyAdminSummary(): Promise<StudyAdminSummary> {
  return requestJson<StudyAdminSummary>("/study/admin/summary");
}
