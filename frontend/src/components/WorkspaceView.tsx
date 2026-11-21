import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { ApiError, checkDraft, generateDraft, sendDraft } from "../api";
import type {
  ClientSummary,
  DraftCheckResponse,
  SendDraftResponse,
  TicketDetail,
} from "../types";
import { formatPct, formatQueueLabel, formatTime } from "../utils/format";
import { sha256Hex } from "../utils/hash";
import { DraftChecksPanel, type CheckBannerState } from "./DraftChecksPanel";

const CHECK_DEBOUNCE_MS = 1500;

interface WorkspaceViewProps {
  activeClient: ClientSummary | null;
  tickets: TicketDetail[];
  loading: boolean;
  error: string | null;
  selectedTicketId: string | null;
  onSelectTicket: (ticketId: string) => void;
  onRefresh: () => Promise<void>;
  onTicketUpdated: (updated: TicketDetail) => void;
  onOpenNewTicket: () => void;
}

export function WorkspaceView({
  activeClient,
  tickets,
  loading,
  error,
  selectedTicketId,
  onSelectTicket,
  onRefresh,
  onTicketUpdated,
  onOpenNewTicket,
}: WorkspaceViewProps) {
  const [queueFilter, setQueueFilter] = useState<string>("all");

  // Draft & live verification state for the active ticket
  const [draftText, setDraftText] = useState<string>("");
  const [checkResult, setCheckResult] = useState<DraftCheckResponse | null>(null);
  const [lastCheckedRawText, setLastCheckedRawText] = useState<string | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [isChecking, setIsChecking] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [draftError, setDraftError] = useState<string | null>(null);
  const [checkError, setCheckError] = useState<string | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const [lastSendResponse, setLastSendResponse] = useState<SendDraftResponse | null>(null);

  const debounceTimerRef = useRef<number | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const checkSeqRef = useRef(0);
  const selectedIdRef = useRef<string | null>(selectedTicketId);
  const draftTextRef = useRef<string>(draftText);
  const ticketsRef = useRef<TicketDetail[]>(tickets);

  ticketsRef.current = tickets;

  const filteredTickets = useMemo(() => {
    if (queueFilter === "all") {
      return tickets;
    }
    return tickets.filter((t) => t.routing.queue === queueFilter);
  }, [tickets, queueFilter]);

  const queueCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const t of tickets) {
      counts[t.routing.queue] = (counts[t.routing.queue] ?? 0) + 1;
    }
    return counts;
  }, [tickets]);

  const selectedTicket = useMemo(
    () => tickets.find((t) => t.ticket_id === selectedTicketId) ?? filteredTickets[0] ?? null,
    [tickets, selectedTicketId, filteredTickets],
  );

  const activeTicketId = selectedTicket?.ticket_id ?? null;
  selectedIdRef.current = activeTicketId;

  // Reset queue filter when switching client
  useEffect(() => {
    setQueueFilter("all");
  }, [activeClient?.client_id]);

  // Keep parent selection synchronized if current filter hides or initially auto-selects first ticket
  useEffect(() => {
    if (selectedTicket && selectedTicket.ticket_id !== selectedTicketId) {
      onSelectTicket(selectedTicket.ticket_id);
    }
  }, [selectedTicket, selectedTicketId, onSelectTicket]);

  const cancelPendingChecks = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    checkSeqRef.current += 1;
    setIsChecking(false);
  }, []);

  // Hydrate editor state ONLY when switching to a different ticket
  useEffect(() => {
    cancelPendingChecks();
    setDraftError(null);
    setCheckError(null);
    setSendError(null);
    setLastSendResponse(null);

    if (!activeTicketId) {
      setDraftText("");
      draftTextRef.current = "";
      setCheckResult(null);
      setLastCheckedRawText(null);
      return;
    }

    const ticket = ticketsRef.current.find((t) => t.ticket_id === activeTicketId);
    if (!ticket) {
      return;
    }

    const existingDraft = ticket.latest_draft_text ?? "";
    const existingCheck = ticket.last_check_result ?? null;
    setDraftText(existingDraft);
    draftTextRef.current = existingDraft;
    setCheckResult(existingCheck);

    if (
      existingCheck &&
      existingDraft.trim().length > 0 &&
      sha256Hex(existingDraft.trim()) === existingCheck.draft_hash
    ) {
      setLastCheckedRawText(existingDraft);
    } else {
      setLastCheckedRawText(null);
    }
  }, [activeTicketId, cancelPendingChecks]);

  // Cleanup timer/fetch on unmount
  useEffect(() => {
    return () => {
      cancelPendingChecks();
    };
  }, [cancelPendingChecks]);

  const trimmedDraft = draftText.trim();
  const currentDraftHash = useMemo(
    () => (trimmedDraft.length > 0 ? sha256Hex(trimmedDraft) : ""),
    [trimmedDraft],
  );

  const isHashFresh =
    checkResult !== null &&
    currentDraftHash.length === 64 &&
    currentDraftHash === checkResult.draft_hash &&
    draftText === lastCheckedRawText;

  const isTicketClosed =
    selectedTicket?.status === "resolved" || selectedTicket?.status === "discarded";

  const bannerState: CheckBannerState = useMemo(() => {
    if (checkError) return "error";
    if (isChecking) return "checking";
    if (trimmedDraft.length === 0) return "idle";
    if (trimmedDraft.length < 5) return "too_short";
    if (!isHashFresh) return "stale";
    if (checkResult && !checkResult.can_send) return "fresh_blocked";
    if (checkResult && checkResult.can_send) return "fresh_pass";
    return "idle";
  }, [checkError, isChecking, trimmedDraft.length, isHashFresh, checkResult]);

  const canSend =
    Boolean(selectedTicket) &&
    !isTicketClosed &&
    !isGenerating &&
    !isChecking &&
    !isSending &&
    trimmedDraft.length >= 5 &&
    isHashFresh &&
    checkResult !== null &&
    checkResult.can_send === true;

  function handleDraftChange(nextValue: string) {
    setDraftText(nextValue);
    draftTextRef.current = nextValue;
    setCheckError(null);
    setSendError(null);

    if (!selectedTicket || isTicketClosed) {
      return;
    }

    // Cancel any existing debounce timer or in-flight check
    cancelPendingChecks();

    const nextTrimmed = nextValue.trim();
    if (nextTrimmed.length < 5) {
      return;
    }

    // If user reverted back to exact already-checked text with matching hash, skip redundant call
    if (
      checkResult &&
      nextValue === lastCheckedRawText &&
      sha256Hex(nextTrimmed) === checkResult.draft_hash
    ) {
      return;
    }

    const targetTicketId = selectedTicket.ticket_id;
    debounceTimerRef.current = window.setTimeout(() => {
      debounceTimerRef.current = null;
      if (selectedIdRef.current !== targetTicketId || draftTextRef.current !== nextValue) {
        return;
      }

      const controller = new AbortController();
      abortControllerRef.current = controller;
      const mySeq = ++checkSeqRef.current;
      setIsChecking(true);

      void checkDraft(targetTicketId, nextTrimmed, controller.signal)
        .then((res) => {
          if (mySeq !== checkSeqRef.current || selectedIdRef.current !== targetTicketId) {
            return;
          }
          setCheckResult(res);
          setLastCheckedRawText(nextValue);
          setIsChecking(false);

          const latestTicket = ticketsRef.current.find((t) => t.ticket_id === targetTicketId);
          if (latestTicket) {
            onTicketUpdated({
              ...latestTicket,
              latest_draft_text: nextValue,
              last_checked_hash: res.draft_hash,
              last_check_result: res,
            });
          }
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") {
            return;
          }
          if (mySeq !== checkSeqRef.current) {
            return;
          }
          setIsChecking(false);
          setCheckError(
            err instanceof ApiError ? err.message : "Failed to verify edited reply draft.",
          );
        });
    }, CHECK_DEBOUNCE_MS);
  }

  async function handleGenerateDraft() {
    if (!selectedTicket) return;
    cancelPendingChecks();
    setDraftError(null);
    setCheckError(null);
    setSendError(null);
    setIsGenerating(true);

    const targetTicketId = selectedTicket.ticket_id;
    try {
      const resp = await generateDraft(targetTicketId);
      if (selectedIdRef.current !== targetTicketId) {
        return;
      }
      setDraftText(resp.draft_text);
      draftTextRef.current = resp.draft_text;
      setCheckResult(resp.check_result);
      setLastCheckedRawText(resp.draft_text);

      const latestTicket = ticketsRef.current.find((t) => t.ticket_id === targetTicketId);
      if (latestTicket) {
        onTicketUpdated({
          ...latestTicket,
          similar_cases: resp.similar_cases,
          initial_draft_text: resp.draft_text,
          latest_draft_text: resp.draft_text,
          last_checked_hash: resp.draft_hash,
          last_check_result: resp.check_result,
        });
      }
    } catch (err) {
      setDraftError(err instanceof ApiError ? err.message : "Failed to generate draft reply.");
    } finally {
      setIsGenerating(false);
    }
  }

  async function handleSend(discard: boolean) {
    if (!selectedTicket) return;
    if (!discard && !canSend) return;

    setSendError(null);
    setIsSending(true);
    const targetTicketId = selectedTicket.ticket_id;

    try {
      const textToSend = discard ? trimmedDraft || "(discarded)" : trimmedDraft;
      const hashToSend = discard
        ? checkResult?.draft_hash ?? sha256Hex(textToSend)
        : checkResult!.draft_hash;

      const resp = await sendDraft(targetTicketId, {
        draft_text: textToSend,
        draft_hash: hashToSend,
        agent_id: "agent-1",
        discard,
      });

      setLastSendResponse(resp);
      const latestTicket = ticketsRef.current.find((t) => t.ticket_id === targetTicketId);
      if (latestTicket) {
        onTicketUpdated({
          ...latestTicket,
          status: resp.status,
          outcome: resp.outcome,
          latest_draft_text: discard ? latestTicket.latest_draft_text : textToSend,
        });
      }
    } catch (err) {
      setSendError(err instanceof ApiError ? err.message : "Failed to record reply action.");
    } finally {
      setIsSending(false);
    }
  }

  const displayedOutcome = lastSendResponse?.outcome ?? selectedTicket?.outcome ?? null;
  const availableQueues = activeClient?.queues ?? [];

  return (
    <div className="workspace-grid" data-testid="workspace-view">
      {/* LEFT PANEL: Priority-Sorted Queue */}
      <aside className="panel" aria-label="Ticket Queue" data-testid="queue-panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Priority Queue ({filteredTickets.length})</h2>
            <span className="panel-subtitle">Sorted by urgency &amp; arrival time</span>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => void onRefresh()}
            disabled={loading}
          >
            {loading ? "..." : "Refresh"}
          </button>
        </div>

        <div className="filter-pills" role="group" aria-label="Filter by queue">
          <button
            type="button"
            className={`filter-pill${queueFilter === "all" ? " active" : ""}`}
            onClick={() => setQueueFilter("all")}
            data-testid="queue-filter-all"
          >
            All ({tickets.length})
          </button>
          {availableQueues.map((q) => (
            <button
              key={q}
              type="button"
              className={`filter-pill${queueFilter === q ? " active" : ""}`}
              onClick={() => setQueueFilter(q)}
              data-testid={`queue-filter-${q}`}
            >
              {formatQueueLabel(q)} ({queueCounts[q] ?? 0})
            </button>
          ))}
        </div>

        {error ? (
          <div className="panel-body">
            <div className="alert alert-error" role="alert">
              {error}
            </div>
            <button type="button" className="btn btn-secondary" onClick={() => void onRefresh()}>
              Retry Loading Tickets
            </button>
          </div>
        ) : loading && tickets.length === 0 ? (
          <div className="empty-state">
            <h3>Loading tickets...</h3>
          </div>
        ) : filteredTickets.length === 0 ? (
          <div className="empty-state" data-testid="queue-empty-state">
            <h3>No complaints in this view</h3>
            <p>
              Submit a new complaint to see Jev routing, Top-3 similar resolved cases, and grounded
              draft verification.
            </p>
            <button type="button" className="btn btn-primary btn-sm" onClick={onOpenNewTicket}>
              + New Complaint
            </button>
          </div>
        ) : (
          <div className="ticket-list" data-testid="ticket-list">
            {filteredTickets.map((ticket) => {
              const isSelected = selectedTicket?.ticket_id === ticket.ticket_id;
              return (
                <button
                  key={ticket.ticket_id}
                  type="button"
                  className={`ticket-item${isSelected ? " selected" : ""}`}
                  onClick={() => onSelectTicket(ticket.ticket_id)}
                  data-testid={`ticket-row-${ticket.ticket_id}`}
                >
                  <div className="ticket-item-top">
                    <div className="badge-row">
                      <span className={`badge badge-priority-${ticket.routing.priority}`}>
                        {ticket.routing.priority.toUpperCase()}
                      </span>
                      {ticket.routing.escalate && (
                        <span className="badge badge-escalate">ESCALATE</span>
                      )}
                      {ticket.routing.needs_review && (
                        <span className="badge badge-review">REVIEW</span>
                      )}
                    </div>
                    <span className="mono" style={{ fontSize: "11px", color: "var(--text-muted)" }}>
                      {ticket.ticket_id}
                    </span>
                  </div>

                  <span className="ticket-item-subject">{ticket.subject}</span>

                  <div className="ticket-item-meta">
                    <span>
                      {formatQueueLabel(ticket.routing.queue)} (
                      {formatPct(ticket.routing.queue_confidence)})
                    </span>
                    {ticket.outcome ? (
                      <span
                        className={`badge ${
                          ticket.outcome === "discarded" ? "badge-neutral" : "badge-ok"
                        }`}
                      >
                        {ticket.outcome}
                      </span>
                    ) : (
                      <span>{ticket.status}</span>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </aside>

      {/* MIDDLE PANEL: Complaint + Jev Routing + Top-3 Similar Cases */}
      <section className="panel" aria-label="Complaint Details" data-testid="complaint-panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Complaint &amp; Similar Resolved Cases</h2>
            <span className="panel-subtitle">
              {selectedTicket ? `${selectedTicket.ticket_id} · ${selectedTicket.client_id}` : "Select a ticket"}
            </span>
          </div>
          {selectedTicket && (
            <span className="badge badge-neutral">{selectedTicket.status.toUpperCase()}</span>
          )}
        </div>

        {!selectedTicket ? (
          <div className="empty-state">
            <h3>Select a complaint</h3>
            <p>Choose a ticket from the priority queue or submit a new complaint to begin.</p>
          </div>
        ) : (
          <div className="panel-body">
            <div>
              <div className="badge-row" style={{ marginBottom: "8px" }}>
                <span className="badge badge-neutral mono">{selectedTicket.ticket_id}</span>
                <span className="panel-subtitle">
                  Received {formatTime(selectedTicket.created_at)}
                </span>
              </div>
              <h1 className="complaint-subject" data-testid="selected-ticket-subject">
                {selectedTicket.subject}
              </h1>
              <p
                className="complaint-body"
                style={{ marginTop: "10px" }}
                data-testid="selected-ticket-message"
              >
                {selectedTicket.message}
              </p>
            </div>

            {/* Jev Routing Decision Card */}
            <div className="routing-card" data-testid="jev-routing-card">
              <div className="badge-row" style={{ justifyContent: "space-between" }}>
                <span className="section-label">Jev Routing Decision</span>
                <div className="badge-row">
                  <span className="badge badge-neutral" data-testid="routing-cache-badge">
                    {selectedTicket.routing.cache_hit ? "cache_hit: true" : "cache_hit: false"}
                  </span>
                  <span
                    className={`badge ${
                      selectedTicket.routing.fallback_used ? "badge-review" : "badge-neutral"
                    }`}
                    data-testid="routing-fallback-badge"
                  >
                    {selectedTicket.routing.fallback_used
                      ? "fallback_used: true"
                      : "fallback_used: false"}
                  </span>
                </div>
              </div>

              <div className="routing-grid">
                <div className="metric-box">
                  <span className="metric-label">Assigned Queue</span>
                  <span className="metric-value" data-testid="routing-queue-value">
                    {formatQueueLabel(selectedTicket.routing.queue)}{" "}
                    <span className="mono" style={{ fontSize: "11.5px", fontWeight: 500 }}>
                      ({selectedTicket.routing.queue})
                    </span>
                  </span>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Queue Confidence</span>
                  <span className="metric-value" data-testid="routing-confidence-value">
                    {formatPct(selectedTicket.routing.queue_confidence)}{" "}
                    <span style={{ fontSize: "11.5px", color: "var(--text-muted)", fontWeight: 500 }}>
                      (gate {formatPct(selectedTicket.routing.threshold_used)})
                    </span>
                  </span>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Priority</span>
                  <span className="metric-value">
                    <span className={`badge badge-priority-${selectedTicket.routing.priority}`}>
                      {selectedTicket.routing.priority.toUpperCase()}
                    </span>{" "}
                    <span className="mono" style={{ fontSize: "11.5px", fontWeight: 500 }}>
                      score {selectedTicket.routing.priority_score.toFixed(1)}
                    </span>
                  </span>
                </div>

                <div className="metric-box">
                  <span className="metric-label">Escalate Probability</span>
                  <span className="metric-value" data-testid="routing-escalate-value">
                    {formatPct(selectedTicket.routing.escalate_probability)}{" "}
                    {selectedTicket.routing.escalate && (
                      <span className="badge badge-escalate">ESCALATE</span>
                    )}
                  </span>
                </div>
              </div>

              {selectedTicket.routing.needs_review && (
                <div className="alert alert-info" style={{ padding: "8px 10px", fontSize: "12.5px" }}>
                  Low routing confidence flagged for team-lead review.{" "}
                  <Link to="/review" style={{ fontWeight: 700, color: "inherit" }}>
                    Open Review Queue →
                  </Link>
                </div>
              )}

              <div className="panel-subtitle mono" style={{ fontSize: "11px" }}>
                model: {selectedTicket.routing.model_id} · {selectedTicket.routing.prompt_version} ·{" "}
                {selectedTicket.routing.latency_ms.toFixed(1)} ms
              </div>
            </div>

            {/* Top-3 Similar Resolved Cases */}
            <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
              <h3 className="section-label">
                Top-{selectedTicket.similar_cases.length} Similar Resolved Cases
              </h3>
              {selectedTicket.similar_cases.length === 0 ? (
                <div className="alert alert-info">
                  No historical resolved cases indexed for this client yet.
                </div>
              ) : (
                <div className="case-list" data-testid="similar-cases-list">
                  {selectedTicket.similar_cases.map((sc) => (
                    <article
                      key={sc.case_id}
                      className="case-card"
                      data-testid={`similar-case-${sc.case_id}`}
                    >
                      <div className="case-header">
                        <div className="badge-row">
                          <span className="badge badge-neutral mono">{sc.case_id}</span>
                          <span className="badge badge-queue">{formatQueueLabel(sc.queue)}</span>
                        </div>
                        <span className="badge badge-ok mono">
                          {formatPct(sc.similarity)} similarity
                        </span>
                      </div>
                      <div className="case-subject">{sc.subject}</div>
                      <p className="case-resolution">{sc.resolution}</p>
                    </article>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>

      {/* RIGHT PANEL: Editable Draft, 1.5s Debounced Re-Check & Send Guard */}
      <section className="panel" aria-label="Reply Copilot" data-testid="copilot-panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">Reply Draft &amp; Verification</h2>
            <span className="panel-subtitle">
              1.5s debounced Jev + deterministic policy-code checks
            </span>
          </div>
          {selectedTicket && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void handleGenerateDraft()}
              disabled={isGenerating || isSending || isTicketClosed}
              data-testid="generate-draft-btn"
            >
              {isGenerating
                ? "Drafting..."
                : draftText.length > 0
                  ? "Regenerate"
                  : "Generate Draft"}
            </button>
          )}
        </div>

        {!selectedTicket ? (
          <div className="empty-state">
            <h3>No active complaint</h3>
            <p>Select a ticket to generate a policy-grounded reply draft.</p>
          </div>
        ) : (
          <div className="panel-body">
            {activeClient && (
              <div className="policy-strip">
                <span>
                  Auto-refund cap: <strong>${activeClient.max_auto_refund_usd}</strong>
                </span>
                <span>·</span>
                <span>
                  Supervisor cap: <strong>${activeClient.max_supervisor_refund_usd}</strong>
                </span>
                <span>·</span>
                <span>
                  Return window: <strong>{activeClient.return_window_days}d</strong>
                </span>
                <span>·</span>
                <span>
                  Refund SLA: <strong>{activeClient.refund_processing_max_days}d</strong>
                </span>
              </div>
            )}

            {draftError && (
              <div className="alert alert-error" role="alert">
                {draftError}
              </div>
            )}

            {sendError && (
              <div className="alert alert-error" role="alert">
                {sendError}
              </div>
            )}

            {displayedOutcome && (
              <div
                className={`outcome-banner${displayedOutcome === "discarded" ? " discarded" : ""}`}
                role="status"
                data-testid="send-outcome-banner"
              >
                <strong>
                  Recorded Outcome:{" "}
                  <span className="mono" data-testid="send-outcome-value">
                    {displayedOutcome}
                  </span>
                </strong>
                <span>
                  Status: {selectedTicket.status}
                  {lastSendResponse
                    ? ` · Verified hash ${lastSendResponse.draft_hash.slice(0, 12)}`
                    : ""}
                </span>
              </div>
            )}

            <div className="form-field">
              <label htmlFor="workspace-reply-textarea">Agent Reply</label>
              <textarea
                id="workspace-reply-textarea"
                className="reply-textarea"
                value={draftText}
                onChange={(e) => handleDraftChange(e.target.value)}
                disabled={isGenerating || isSending || isTicketClosed}
                placeholder='Click "Generate Draft" to create a grounded reply, or write your own reply here...'
                data-testid="reply-textarea"
              />
            </div>

            <DraftChecksPanel
              checkResult={checkResult}
              bannerState={bannerState}
              errorMessage={checkError}
            />

            <div className="action-bar">
              <div className="action-bar-group">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!canSend}
                  onClick={() => void handleSend(false)}
                  data-testid="send-reply-btn"
                >
                  {isSending ? "Sending..." : "Send Reply"}
                </button>
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={isGenerating || isSending || isTicketClosed}
                  onClick={() => void handleGenerateDraft()}
                  data-testid="regenerate-draft-btn"
                >
                  Regenerate
                </button>
              </div>

              <button
                type="button"
                className="btn btn-danger-outline"
                disabled={isGenerating || isSending || isTicketClosed}
                onClick={() => void handleSend(true)}
                data-testid="discard-draft-btn"
              >
                Discard
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
