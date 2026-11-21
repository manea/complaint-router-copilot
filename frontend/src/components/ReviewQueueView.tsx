import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ApiError, reviewTicket } from "../api";
import type { ClientSummary, TicketDetail } from "../types";
import { formatPct, formatQueueLabel, formatTime } from "../utils/format";

interface ReviewQueueViewProps {
  activeClient: ClientSummary | null;
  tickets: TicketDetail[];
  loading: boolean;
  error: string | null;
  onRefresh: () => Promise<void>;
  onTicketUpdated: (updated: TicketDetail) => void;
  onSelectTicketForWorkspace: (ticketId: string) => void;
  onOpenNewTicket: () => void;
}

export function ReviewQueueView({
  activeClient,
  tickets,
  loading,
  error,
  onRefresh,
  onTicketUpdated,
  onSelectTicketForWorkspace,
  onOpenNewTicket,
}: ReviewQueueViewProps) {
  const navigate = useNavigate();
  const reviewTickets = tickets.filter((t) => t.routing.needs_review);

  const [selectedQueues, setSelectedQueues] = useState<Record<string, string>>({});
  const [reviewerIds, setReviewerIds] = useState<Record<string, string>>({});
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [submittingId, setSubmittingId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [lastApproved, setLastApproved] = useState<{
    ticketId: string;
    queue: string;
  } | null>(null);

  useEffect(() => {
    setSelectedQueues((prev) => {
      const next = { ...prev };
      for (const ticket of reviewTickets) {
        if (!next[ticket.ticket_id]) {
          next[ticket.ticket_id] = ticket.routing.queue;
        }
      }
      return next;
    });
  }, [reviewTickets]);

  async function handleApprove(ticket: TicketDetail) {
    const approvedQueue =
      selectedQueues[ticket.ticket_id] ??
      activeClient?.queues[0] ??
      ticket.routing.queue;
    const reviewerId = (reviewerIds[ticket.ticket_id] ?? "lead-1").trim() || "lead-1";
    const noteText = (notes[ticket.ticket_id] ?? "").trim();

    setActionError(null);
    setSubmittingId(ticket.ticket_id);
    try {
      const updated = await reviewTicket(ticket.ticket_id, {
        approved_queue: approvedQueue,
        reviewer_id: reviewerId,
        note: noteText || null,
      });
      onTicketUpdated(updated);
      setLastApproved({ ticketId: updated.ticket_id, queue: updated.routing.queue });
    } catch (err) {
      setActionError(err instanceof ApiError ? err.message : "Failed to submit review decision.");
    } finally {
      setSubmittingId(null);
    }
  }

  return (
    <section data-testid="review-queue-view">
      <div className="page-header">
        <div>
          <h1 className="page-title">Team-Lead Review Queue</h1>
          <p className="page-description">
            Low-confidence complaints below the client routing threshold (
            {activeClient ? formatPct(activeClient.confidence_threshold) : "70%"}) require
            team-lead verification before entering an agent queue.
          </p>
        </div>
        <div className="action-bar-group">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => void onRefresh()}
            disabled={loading}
          >
            {loading ? "Refreshing..." : "Refresh Queue"}
          </button>
          <button type="button" className="btn btn-primary" onClick={onOpenNewTicket}>
            + New Complaint
          </button>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" role="alert" style={{ marginBottom: "14px" }}>
          {error}
        </div>
      )}

      {actionError && (
        <div className="alert alert-error" role="alert" style={{ marginBottom: "14px" }}>
          {actionError}
        </div>
      )}

      {lastApproved && (
        <div
          className="alert alert-success"
          role="status"
          data-testid="review-approved-banner"
          style={{
            marginBottom: "14px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: "12px",
            flexWrap: "wrap",
          }}
        >
          <span>
            Ticket <strong className="mono">{lastApproved.ticketId}</strong> approved and routed to{" "}
            <strong>{formatQueueLabel(lastApproved.queue)}</strong> (
            <span className="mono">{lastApproved.queue}</span>).
          </span>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              onSelectTicketForWorkspace(lastApproved.ticketId);
              navigate("/");
            }}
          >
            Open in Workspace
          </button>
        </div>
      )}

      {loading && reviewTickets.length === 0 ? (
        <div className="panel">
          <div className="empty-state">
            <h3>Loading review queue...</h3>
          </div>
        </div>
      ) : reviewTickets.length === 0 ? (
        <div className="panel" data-testid="review-empty-state">
          <div className="empty-state">
            <h3>No low-confidence tickets waiting</h3>
            <p>
              All routed complaints for{" "}
              <strong>{activeClient?.display_name ?? "this client"}</strong> meet or exceed the
              confidence gate.
            </p>
            <button type="button" className="btn btn-secondary" onClick={onOpenNewTicket}>
              Submit an Ambiguous Complaint
            </button>
          </div>
        </div>
      ) : (
        <div className="review-list">
          {reviewTickets.map((ticket) => {
            const sortedProbs = Object.entries(ticket.routing.queue_probabilities).sort(
              ([, a], [, b]) => b - a,
            );
            const queueOptions = activeClient?.queues ?? Object.keys(ticket.routing.queue_probabilities);
            const chosenQueue = selectedQueues[ticket.ticket_id] ?? ticket.routing.queue;

            return (
              <article
                key={ticket.ticket_id}
                className="review-card"
                data-testid={`review-card-${ticket.ticket_id}`}
              >
                <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
                  <div className="badge-row">
                    <span className="badge badge-neutral mono">{ticket.ticket_id}</span>
                    <span className={`badge badge-priority-${ticket.routing.priority}`}>
                      {ticket.routing.priority.toUpperCase()}
                    </span>
                    {ticket.routing.escalate && (
                      <span className="badge badge-escalate">
                        Escalate ({formatPct(ticket.routing.escalate_probability)})
                      </span>
                    )}
                    <span className="badge badge-review">
                      Confidence {formatPct(ticket.routing.queue_confidence)} &lt;{" "}
                      {formatPct(ticket.routing.threshold_used)}
                    </span>
                    <span className="panel-subtitle">{formatTime(ticket.created_at)}</span>
                  </div>

                  <div>
                    <h2 className="complaint-subject">{ticket.subject}</h2>
                    <p className="complaint-body" style={{ marginTop: "8px" }}>
                      {ticket.message}
                    </p>
                  </div>

                  <div>
                    <h3 className="section-label" style={{ marginBottom: "8px" }}>
                      Jev Queue Probability Breakdown
                    </h3>
                    <div className="prob-bars" data-testid={`review-probs-${ticket.ticket_id}`}>
                      {sortedProbs.map(([queueId, prob]) => (
                        <div className="prob-row" key={queueId}>
                          <span className="mono" title={queueId}>
                            {queueId}
                          </span>
                          <div className="prob-track">
                            <div
                              className={`prob-fill${prob < ticket.routing.threshold_used ? " low" : ""}`}
                              style={{ width: `${Math.max(2, Math.round(prob * 100))}%` }}
                            />
                          </div>
                          <span className="mono" style={{ textAlign: "right", fontWeight: 600 }}>
                            {formatPct(prob)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="review-form">
                  <h3 className="panel-title">Team-Lead Routing Override</h3>

                  <div className="form-field">
                    <label htmlFor={`approve-queue-${ticket.ticket_id}`}>Approved Queue</label>
                    <select
                      id={`approve-queue-${ticket.ticket_id}`}
                      className="form-select"
                      value={chosenQueue}
                      onChange={(e) =>
                        setSelectedQueues((prev) => ({
                          ...prev,
                          [ticket.ticket_id]: e.target.value,
                        }))
                      }
                      data-testid={`review-queue-select-${ticket.ticket_id}`}
                    >
                      {queueOptions.map((q) => (
                        <option key={q} value={q}>
                          {formatQueueLabel(q)} ({q})
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="form-field">
                    <label htmlFor={`reviewer-id-${ticket.ticket_id}`}>Reviewer ID</label>
                    <input
                      id={`reviewer-id-${ticket.ticket_id}`}
                      className="form-input"
                      type="text"
                      value={reviewerIds[ticket.ticket_id] ?? "lead-1"}
                      onChange={(e) =>
                        setReviewerIds((prev) => ({
                          ...prev,
                          [ticket.ticket_id]: e.target.value,
                        }))
                      }
                      maxLength={64}
                    />
                  </div>

                  <div className="form-field">
                    <label htmlFor={`review-note-${ticket.ticket_id}`}>Optional Override Note</label>
                    <input
                      id={`review-note-${ticket.ticket_id}`}
                      className="form-input"
                      type="text"
                      value={notes[ticket.ticket_id] ?? ""}
                      onChange={(e) =>
                        setNotes((prev) => ({
                          ...prev,
                          [ticket.ticket_id]: e.target.value,
                        }))
                      }
                      placeholder="Reason for queue selection..."
                      maxLength={500}
                    />
                  </div>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={submittingId === ticket.ticket_id}
                    onClick={() => void handleApprove(ticket)}
                    data-testid={`review-approve-btn-${ticket.ticket_id}`}
                  >
                    {submittingId === ticket.ticket_id ? "Submitting..." : "Approve & Route Ticket"}
                  </button>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
