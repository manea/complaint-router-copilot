import { useEffect, useState, type FormEvent } from "react";
import { ApiError, createTicket } from "../api";
import type { ClientSummary, TicketDetail } from "../types";

interface NewTicketModalProps {
  isOpen: boolean;
  clients: ClientSummary[];
  defaultClientId: string;
  onClose: () => void;
  onCreated: (ticket: TicketDetail) => void;
}

export function NewTicketModal({
  isOpen,
  clients,
  defaultClientId,
  onClose,
  onCreated,
}: NewTicketModalProps) {
  const [clientId, setClientId] = useState(defaultClientId);
  const [customerId, setCustomerId] = useState("CUST-1042");
  const [subject, setSubject] = useState("");
  const [message, setMessage] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen) {
      setClientId(defaultClientId || clients[0]?.client_id || "acme_support");
      setError(null);
    }
  }, [isOpen, defaultClientId, clients]);

  if (!isOpen) {
    return null;
  }

  function fillClearSample() {
    setError(null);
    if (clientId === "telecom_demo") {
      setCustomerId("SUB-7721");
      setSubject("Unexpected international roaming charge on monthly bill");
      setMessage(
        "Hello GulfTel team, my latest mobile bill includes an unexpected international roaming overcharge of $65 even though roaming was disabled. Please review the invoice and issue a bill credit.",
      );
      return;
    }
    setCustomerId("CUST-4821");
    setSubject("Duplicate invoice charge on monthly subscription");
    setMessage(
      "Hello, my credit card was charged twice for invoice #4821 this billing cycle. Please review the duplicate payment charge and process a refund as soon as possible.",
    );
  }

  function fillAmbiguousSample() {
    setError(null);
    setCustomerId("CUST-9015");
    setSubject("Following up on yesterday's conversation");
    setMessage(
      "Hi there, I wanted to check in regarding the matter we briefly touched on yesterday afternoon. Could someone clarify the next steps when convenient?",
    );
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const created = await createTicket({
        client_id: clientId,
        customer_id: customerId.trim(),
        subject: subject.trim(),
        message: message.trim(),
      });
      setSubject("");
      setMessage("");
      onCreated(created);
      onClose();
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Failed to submit complaint. Please check API availability.");
      }
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="new-ticket-modal-title"
      data-testid="new-ticket-modal"
      onClick={(e) => {
        if (e.target === e.currentTarget && !submitting) {
          onClose();
        }
      }}
    >
      <div className="modal-card">
        <div className="modal-header">
          <h2 id="new-ticket-modal-title">Submit New Customer Complaint</h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={onClose}
            disabled={submitting}
          >
            Close
          </button>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="modal-body">
            <div className="badge-row">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={fillClearSample}
                data-testid="fill-sample-ticket-btn"
              >
                Fill Sample Ticket
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={fillAmbiguousSample}
                data-testid="fill-ambiguous-ticket-btn"
              >
                Fill Ambiguous (Review Queue)
              </button>
            </div>

            {error && (
              <div className="alert alert-error" role="alert" data-testid="new-ticket-error">
                {error}
              </div>
            )}

            <div className="form-field">
              <label htmlFor="ticket-client-id">Client Taxonomy</label>
              <select
                id="ticket-client-id"
                className="form-select"
                value={clientId}
                onChange={(e) => setClientId(e.target.value)}
                required
              >
                {clients.map((c) => (
                  <option key={c.client_id} value={c.client_id}>
                    {c.display_name} ({c.client_id})
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label htmlFor="ticket-customer-id">Customer Reference ID</label>
              <input
                id="ticket-customer-id"
                className="form-input"
                type="text"
                value={customerId}
                onChange={(e) => setCustomerId(e.target.value)}
                placeholder="CUST-1042"
                required
                minLength={2}
                maxLength={64}
              />
              <span className="form-hint">
                Opaque alphanumeric reference (2-64 chars, never logged in audit records).
              </span>
            </div>

            <div className="form-field">
              <label htmlFor="ticket-subject">Complaint Subject</label>
              <input
                id="ticket-subject"
                className="form-input"
                type="text"
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                placeholder="Short summary of the customer's issue"
                required
                minLength={3}
                maxLength={300}
                data-testid="new-ticket-subject"
              />
            </div>

            <div className="form-field">
              <label htmlFor="ticket-message">Complaint Body</label>
              <textarea
                id="ticket-message"
                className="form-textarea"
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Full customer complaint message..."
                required
                minLength={5}
                maxLength={10000}
                data-testid="new-ticket-message"
              />
            </div>
          </div>

          <div className="modal-footer">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onClose}
              disabled={submitting}
            >
              Cancel
            </button>
            <button
              type="submit"
              className="btn btn-primary"
              disabled={submitting}
              data-testid="submit-new-ticket-btn"
            >
              {submitting ? "Routing..." : "Route & Submit Ticket"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
