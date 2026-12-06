import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from "react";
import {
  ApiError,
  checkDraft,
  exportBlindedStudy,
  fetchNextStudyItem,
  startStudySession,
  submitStudyItem,
} from "../api";
import type {
  ClientSummary,
  DraftCheckResponse,
  StudyBlindedExportRow,
  StudyItemOut,
  StudySessionStatus,
} from "../types";
import { buildBlindedStudyCsv, triggerCsvDownload } from "../utils/csv";
import { formatDurationMs, formatPct, formatQueueLabel } from "../utils/format";
import { sha256Hex } from "../utils/hash";
import { generateShortId } from "../utils/id";
import { DraftChecksPanel, type CheckBannerState } from "./DraftChecksPanel";
import { StudyGuideCard } from "./StudyGuideCard";

const STUDY_CHECK_DEBOUNCE_MS = 1500;
const EVEN_TICKET_COUNTS = [2, 4, 6, 8, 10, 12, 16, 20];

interface StudyViewProps {
  clients: ClientSummary[];
  defaultClientId: string;
}

export function StudyView({ clients, defaultClientId }: StudyViewProps) {
  // Setup form state
  const [participantId, setParticipantId] = useState(() => generateShortId("P"));
  const [clientId, setClientId] = useState(defaultClientId || "acme_support");
  const [numTickets, setNumTickets] = useState(6);

  // Active session state
  const [session, setSession] = useState<StudySessionStatus | null>(null);
  const [currentItem, setCurrentItem] = useState<StudyItemOut | null>(null);
  const [replyText, setReplyText] = useState("");
  const [elapsedMs, setElapsedMs] = useState(0);

  // Copilot live check state (used ONLY during copilot items)
  const [checkResult, setCheckResult] = useState<DraftCheckResponse | null>(null);
  const [lastCheckedRawText, setLastCheckedRawText] = useState<string | null>(null);
  const [isChecking, setIsChecking] = useState(false);
  const [checkError, setCheckError] = useState<string | null>(null);

  // Export & async state
  const [blindedRows, setBlindedRows] = useState<StudyBlindedExportRow[] | null>(null);
  const [starting, setStarting] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportSuccess, setExportSuccess] = useState<string | null>(null);

  const itemStartRef = useRef<number>(0);
  const debounceTimerRef = useRef<number | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const checkSeqRef = useRef(0);
  const replyTextRef = useRef("");

  useEffect(() => {
    if (!session && defaultClientId) {
      setClientId(defaultClientId);
    }
  }, [defaultClientId, session]);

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

  // Live open-to-send timer while an item is active
  useEffect(() => {
    if (!currentItem) {
      return;
    }
    itemStartRef.current = performance.now();
    setElapsedMs(0);
    const id = window.setInterval(() => {
      setElapsedMs(Math.round(performance.now() - itemStartRef.current));
    }, 50);
    return () => window.clearInterval(id);
  }, [currentItem]);

  useEffect(() => {
    return () => cancelPendingChecks();
  }, [cancelPendingChecks]);

  const loadItemIntoState = useCallback(
    (item: StudyItemOut | null) => {
      cancelPendingChecks();
      setCurrentItem(item);
      setCheckError(null);
      if (!item) {
        setReplyText("");
        replyTextRef.current = "";
        setCheckResult(null);
        setLastCheckedRawText(null);
        return;
      }

      if (item.condition === "copilot") {
        const initialDraft = item.draft_text ?? "";
        setReplyText(initialDraft);
        replyTextRef.current = initialDraft;
        setCheckResult(item.check_result ?? null);
        setLastCheckedRawText(item.check_result ? initialDraft : null);
      } else {
        // Pure clean control condition: blank reply box, no AI hints
        setReplyText("");
        replyTextRef.current = "";
        setCheckResult(null);
        setLastCheckedRawText(null);
      }
    },
    [cancelPendingChecks],
  );

  async function handleStartSession(event: FormEvent) {
    event.preventDefault();
    setError(null);
    setExportSuccess(null);
    setBlindedRows(null);
    setStarting(true);

    try {
      const created = await startStudySession({
        participant_id: participantId.trim(),
        client_id: clientId,
        num_tickets: numTickets,
      });
      setSession(created);
      const firstItem = await fetchNextStudyItem(created.session_id);
      loadItemIntoState(firstItem);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to start user study session.");
    } finally {
      setStarting(false);
    }
  }

  function handleReplyChange(nextText: string) {
    setReplyText(nextText);
    replyTextRef.current = nextText;
    setCheckError(null);

    if (!currentItem || currentItem.condition !== "copilot") {
      return;
    }

    cancelPendingChecks();
    const trimmed = nextText.trim();
    if (trimmed.length < 5) {
      return;
    }
    if (
      checkResult &&
      nextText === lastCheckedRawText &&
      sha256Hex(trimmed) === checkResult.draft_hash
    ) {
      return;
    }

    const ticketId = currentItem.ticket_id;
    debounceTimerRef.current = window.setTimeout(() => {
      debounceTimerRef.current = null;
      if (replyTextRef.current !== nextText) {
        return;
      }
      const controller = new AbortController();
      abortControllerRef.current = controller;
      const mySeq = ++checkSeqRef.current;
      setIsChecking(true);

      void checkDraft(ticketId, trimmed, controller.signal)
        .then((res) => {
          if (mySeq !== checkSeqRef.current) return;
          setCheckResult(res);
          setLastCheckedRawText(nextText);
          setIsChecking(false);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          if (mySeq !== checkSeqRef.current) return;
          setIsChecking(false);
          setCheckError(err instanceof ApiError ? err.message : "Failed to verify reply.");
        });
    }, STUDY_CHECK_DEBOUNCE_MS);
  }

  async function handleSubmitItem(event: FormEvent) {
    event.preventDefault();
    if (!session || !currentItem) return;

    const trimmed = replyText.trim();
    if (trimmed.length < 5) {
      setError("Reply must contain at least 5 characters.");
      return;
    }

    setError(null);
    setSubmitting(true);
    cancelPendingChecks();

    // Clamp to backend contract [100, 3_600_000] ms
    const rawElapsed = performance.now() - itemStartRef.current;
    const handlingTimeMs = Math.min(3_600_000, Math.max(100, Math.round(rawElapsed)));

    try {
      const updatedStatus = await submitStudyItem(session.session_id, {
        item_index: currentItem.item_index,
        reply_text: trimmed,
        handling_time_ms: handlingTimeMs,
        draft_hash:
          currentItem.condition === "copilot"
            ? checkResult?.draft_hash ?? currentItem.draft_hash ?? sha256Hex(trimmed)
            : null,
      });
      setSession(updatedStatus);

      if (updatedStatus.done) {
        loadItemIntoState(null);
        const rows = await exportBlindedStudy(updatedStatus.session_id);
        setBlindedRows(rows);
      } else {
        const nextItem = await fetchNextStudyItem(updatedStatus.session_id);
        loadItemIntoState(nextItem);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to submit study response.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDownloadBlindedCsv() {
    if (!session) return;
    setError(null);
    setExportSuccess(null);
    setExporting(true);
    try {
      const rows = await exportBlindedStudy(session.session_id);
      setBlindedRows(rows);
      const csvText = buildBlindedStudyCsv(rows);
      const filename = `study-${session.session_id}-blinded.csv`;
      triggerCsvDownload(filename, csvText);
      setExportSuccess(
        `Downloaded ${filename} (${rows.length} blinded rows; condition column omitted).`,
      );
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to export blinded CSV.");
    } finally {
      setExporting(false);
    }
  }

  function handleResetStudy() {
    cancelPendingChecks();
    setSession(null);
    setCurrentItem(null);
    setBlindedRows(null);
    setReplyText("");
    setError(null);
    setExportSuccess(null);
  }

  const trimmedReply = replyText.trim();
  const copilotBannerState: CheckBannerState = useMemo(() => {
    if (!currentItem || currentItem.condition !== "copilot") return "idle";
    if (checkError) return "error";
    if (isChecking) return "checking";
    if (trimmedReply.length === 0) return "idle";
    if (trimmedReply.length < 5) return "too_short";
    const fresh =
      checkResult !== null &&
      sha256Hex(trimmedReply) === checkResult.draft_hash &&
      replyText === lastCheckedRawText;
    if (!fresh) return "stale";
    return checkResult.can_send ? "fresh_pass" : "fresh_blocked";
  }, [currentItem, checkError, isChecking, trimmedReply, checkResult, replyText, lastCheckedRawText]);

  // 1. Setup Screen
  if (!session) {
    return (
      <section data-testid="study-setup-view">
        <div className="study-setup-card">
          <div>
            <h1 className="page-title">Blinded Counterbalanced User Study</h1>
            <p className="page-description">
              Compare agent handling speed and blinded reply quality between{" "}
              <strong>Copilot</strong> (routing + Top-3 similar cases + grounded draft + 5 checks)
              and <strong>Manual Control</strong> (complaint text and blank reply box only).
            </p>
          </div>

          {error && (
            <div className="alert alert-error" role="alert">
              {error}
            </div>
          )}

          <form
            onSubmit={handleStartSession}
            style={{ display: "flex", flexDirection: "column", gap: "14px" }}
          >
            <div className="form-field">
              <label htmlFor="study-participant-id">Participant ID (Auto-generated)</label>
              <div className="study-id-input-row">
                <input
                  id="study-participant-id"
                  className="form-input"
                  type="text"
                  value={participantId}
                  onChange={(e) => setParticipantId(e.target.value)}
                  required
                  minLength={2}
                  maxLength={64}
                  placeholder="P-7K2M"
                  data-testid="study-participant-input"
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setParticipantId(generateShortId("P"))}
                  data-testid="study-new-id-btn"
                >
                  New ID
                </button>
              </div>
              <span className="form-hint">
                Unique anonymous ID assigned automatically — ready to start.
              </span>
            </div>

            <div className="form-field">
              <label htmlFor="study-client-id">Client Taxonomy</label>
              <select
                id="study-client-id"
                className="form-select"
                value={clientId}
                onChange={(e) => setClientId(e.target.value)}
                data-testid="study-client-select"
              >
                {clients.map((c) => (
                  <option key={c.client_id} value={c.client_id}>
                    {c.display_name} ({c.client_id})
                  </option>
                ))}
              </select>
            </div>

            <div className="form-field">
              <label htmlFor="study-num-tickets">Number of Tickets (Even for A/B Balance)</label>
              <select
                id="study-num-tickets"
                className="form-select"
                value={numTickets}
                onChange={(e) => setNumTickets(Number(e.target.value))}
                data-testid="study-ticket-count-select"
              >
                {EVEN_TICKET_COUNTS.map((count) => (
                  <option key={count} value={count}>
                    {count} tickets ({count / 2} copilot / {count / 2} manual)
                  </option>
                ))}
              </select>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={starting || participantId.trim().length < 2}
              data-testid="study-start-btn"
            >
              {starting ? "Starting Session..." : "Start Study Session"}
            </button>
          </form>
        </div>
        <StudyGuideCard mode="study" autoMinimize={false} />
      </section>
    );
  }

  // 3. Completion Screen
  if (session.done || !currentItem) {
    return (
      <section data-testid="study-complete-panel">
        <div className="study-complete-card">
          <div className="badge-row" style={{ justifyContent: "space-between" }}>
            <div>
              <h1 className="page-title">Study Session Complete</h1>
              <p className="page-description">
                Participant <strong>{session.participant_id}</strong> completed{" "}
                <strong>
                  {session.completed_items}/{session.total_items}
                </strong>{" "}
                timed complaints (Session <span className="mono">{session.session_id}</span> ·
                counterbalance order <span className="mono">{session.order}</span>).
              </p>
            </div>
            <div className="action-bar-group">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => void handleDownloadBlindedCsv()}
                disabled={exporting}
                data-testid="download-blinded-csv-btn"
              >
                {exporting ? "Preparing CSV..." : "Download Blinded CSV"}
              </button>
              <button type="button" className="btn btn-secondary" onClick={handleResetStudy}>
                New Session
              </button>
            </div>
          </div>

          {error && (
            <div className="alert alert-error" role="alert">
              {error}
            </div>
          )}

          {exportSuccess && (
            <div className="alert alert-success" role="status" data-testid="export-success-banner">
              {exportSuccess}
            </div>
          )}

          {blindedRows && (
            <div>
              <h2 className="section-label" style={{ marginBottom: "10px" }}>
                Blinded Export Preview ({blindedRows.length} rows — condition omitted for blind
                grading)
              </h2>
              <div className="data-table-wrap">
                <table className="data-table" data-testid="blinded-export-table">
                  <thead>
                    <tr>
                      <th>blind_id</th>
                      <th>subject</th>
                      <th>complaint_message</th>
                      <th>reply_text</th>
                      <th>rubric_resolves_issue</th>
                      <th>rubric_follows_policy</th>
                      <th>rubric_tone</th>
                    </tr>
                  </thead>
                  <tbody>
                    {blindedRows.map((row) => (
                      <tr key={row.blind_id}>
                        <td className="mono">{row.blind_id}</td>
                        <td>{row.subject}</td>
                        <td>{row.complaint_message}</td>
                        <td>{row.reply_text}</td>
                        <td>{row.rubric_resolves_issue || "—"}</td>
                        <td>{row.rubric_follows_policy || "—"}</td>
                        <td>{row.rubric_tone || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
        <StudyGuideCard mode="study" autoMinimize />
      </section>
    );
  }

  // 2. Active Study Item Screen
  const isCopilot = currentItem.condition === "copilot";

  return (
    <section data-testid="study-active-view" data-condition={currentItem.condition}>
      <div className="study-topbar">
        <div className="badge-row">
          <span className="badge badge-neutral mono">{session.session_id}</span>
          <span className="badge badge-queue">
            Item {currentItem.item_index + 1} of {currentItem.total_items}
          </span>
          <span className="panel-subtitle">Participant: {session.participant_id}</span>
        </div>

        <div className="timer-pill" data-testid="study-timer" aria-live="off">
          <span>Open-to-Send Timer:</span>
          <span>{formatDurationMs(elapsedMs)}</span>
        </div>
      </div>

      {error && (
        <div className="alert alert-error" role="alert" style={{ marginBottom: "14px" }}>
          {error}
        </div>
      )}

      {!isCopilot ? (
        /* CLEAN MANUAL CONTROL CONDITION: Subject + Complaint + Blank Reply Box ONLY */
        <form
          onSubmit={handleSubmitItem}
          className="study-manual-shell"
          data-testid="study-manual-panel"
        >
          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Customer Complaint</h2>
              <span className="panel-subtitle mono">{currentItem.ticket_id}</span>
            </div>
            <div className="panel-body">
              <h1 className="complaint-subject" data-testid="study-item-subject">
                {currentItem.subject}
              </h1>
              <p className="complaint-body" data-testid="study-item-message">
                {currentItem.message}
              </p>
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Your Reply</h2>
            </div>
            <div className="panel-body">
              <div className="form-field">
                <label htmlFor="study-manual-reply">Write your response to the customer</label>
                <textarea
                  id="study-manual-reply"
                  className="reply-textarea"
                  value={replyText}
                  onChange={(e) => handleReplyChange(e.target.value)}
                  placeholder="Type your reply from scratch..."
                  required
                  minLength={5}
                  data-testid="study-reply-input"
                />
              </div>
              <div className="action-bar">
                <span className="form-hint">Minimum 5 characters to submit.</span>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submitting || trimmedReply.length < 5}
                  data-testid="study-submit-btn"
                >
                  {submitting ? "Submitting..." : "Submit Reply"}
                </button>
              </div>
            </div>
          </div>
        </form>
      ) : (
        /* COPILOT CONDITION: Queue/Priority + Similar Cases + Draft + Verification Badges */
        <form
          onSubmit={handleSubmitItem}
          className="study-copilot-grid"
          data-testid="study-copilot-panel"
        >
          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Complaint &amp; Copilot Context</h2>
              <div className="badge-row">
                {currentItem.queue && (
                  <span className="badge badge-queue" data-testid="study-copilot-queue">
                    {formatQueueLabel(currentItem.queue)}
                  </span>
                )}
                {currentItem.priority && (
                  <span
                    className={`badge badge-priority-${currentItem.priority}`}
                    data-testid="study-copilot-priority"
                  >
                    {currentItem.priority.toUpperCase()}
                  </span>
                )}
              </div>
            </div>
            <div className="panel-body">
              <div>
                <h1 className="complaint-subject" data-testid="study-item-subject">
                  {currentItem.subject}
                </h1>
                <p
                  className="complaint-body"
                  style={{ marginTop: "10px" }}
                  data-testid="study-item-message"
                >
                  {currentItem.message}
                </p>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
                <h3 className="section-label">
                  Top-{currentItem.similar_cases.length} Similar Resolved Cases
                </h3>
                <div className="case-list" data-testid="study-similar-cases">
                  {currentItem.similar_cases.map((sc) => (
                    <article key={sc.case_id} className="case-card">
                      <div className="case-header">
                        <div className="badge-row">
                          <span className="badge badge-neutral mono">{sc.case_id}</span>
                          <span className="badge badge-queue">{formatQueueLabel(sc.queue)}</span>
                        </div>
                        <span className="badge badge-ok mono">
                          {formatPct(sc.similarity)} match
                        </span>
                      </div>
                      <div className="case-subject">{sc.subject}</div>
                      <p className="case-resolution">{sc.resolution}</p>
                    </article>
                  ))}
                </div>
              </div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Copilot Draft &amp; Checks</h2>
              <span className="panel-subtitle mono">{currentItem.ticket_id}</span>
            </div>
            <div className="panel-body">
              <div className="form-field">
                <label htmlFor="study-copilot-reply">Review &amp; edit reply before submitting</label>
                <textarea
                  id="study-copilot-reply"
                  className="reply-textarea"
                  value={replyText}
                  onChange={(e) => handleReplyChange(e.target.value)}
                  required
                  minLength={5}
                  data-testid="study-reply-input"
                />
              </div>

              <DraftChecksPanel
                checkResult={checkResult}
                bannerState={copilotBannerState}
                errorMessage={checkError}
              />

              <div className="action-bar">
                <span className="form-hint">Edits automatically re-check after 1.5s pause.</span>
                <button
                  type="submit"
                  className="btn btn-primary"
                  disabled={submitting || trimmedReply.length < 5}
                  data-testid="study-submit-btn"
                >
                  {submitting ? "Submitting..." : "Submit Reply"}
                </button>
              </div>
            </div>
          </div>
        </form>
      )}
      <StudyGuideCard mode="study" autoMinimize />
    </section>
  );
}
