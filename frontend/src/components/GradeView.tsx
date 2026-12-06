import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ApiError,
  listBlindStudyItems,
  listBlindTwitterItems,
  submitBlindStudyGrade,
  submitBlindTwitterAnnotation,
} from "../api";
import type {
  BlindStudyGradeItem,
  BlindTwitterItem,
  BlindTwitterQueueOption,
} from "../types";
import { generateShortId } from "../utils/id";
import { StudyGuideCard } from "./StudyGuideCard";

type GradeTab = "study" | "twitter";

const STUDY_GRADER_KEY = "cr_blind_grader_id";
const TWITTER_ANNOTATOR_KEY = "cr_twitter_annotator_id";

const RUBRIC_SCALE = [1, 2, 3, 4, 5] as const;

const RUBRIC_DIMS = [
  {
    key: "resolves_issue" as const,
    label: "Resolves Issue",
    hint: "Addresses the customer's actual problem accurately and clearly.",
  },
  {
    key: "follows_policy" as const,
    label: "Follows Policy",
    hint: "Stays within refund caps ($150 auto / $500 supervisor), return window (30d), and SLA.",
  },
  {
    key: "tone" as const,
    label: "Tone",
    hint: "Empathetic, clear, calm, and helpful customer-support phrasing.",
  },
];

export function GradeView() {
  const initialTab: GradeTab =
    new URLSearchParams(window.location.search).get("tab") === "twitter" ? "twitter" : "study";
  const [activeTab, setActiveTab] = useState<GradeTab>(initialTab);

  // Tab 1: Blind study grader state
  const [graderId, setGraderId] = useState<string>(
    () => localStorage.getItem(STUDY_GRADER_KEY) || generateShortId("G"),
  );
  const [studyItems, setStudyItems] = useState<BlindStudyGradeItem[]>([]);
  const [policySummary, setPolicySummary] = useState("");
  const [studyTotal, setStudyTotal] = useState(0);
  const [studyGradedCount, setStudyGradedCount] = useState(0);
  const [studyIndex, setStudyIndex] = useState(0);
  const [pendingOnlyStudy, setPendingOnlyStudy] = useState(false);
  const [resolvesScore, setResolvesScore] = useState<number | null>(null);
  const [policyScore, setPolicyScore] = useState<number | null>(null);
  const [toneScore, setToneScore] = useState<number | null>(null);
  const [studyLoading, setStudyLoading] = useState(false);
  const [studySaving, setStudySaving] = useState(false);
  const [studyError, setStudyError] = useState<string | null>(null);
  const [studyNotice, setStudyNotice] = useState<string | null>(null);

  // Tab 2: Blind Twitter-50 annotator state
  const [annotatorId, setAnnotatorId] = useState<string>(
    () => localStorage.getItem(TWITTER_ANNOTATOR_KEY) || generateShortId("A"),
  );
  const [twitterQueues, setTwitterQueues] = useState<BlindTwitterQueueOption[]>([]);
  const [twitterItems, setTwitterItems] = useState<BlindTwitterItem[]>([]);
  const [twitterTotal, setTwitterTotal] = useState(0);
  const [twitterAnnotatedCount, setTwitterAnnotatedCount] = useState(0);
  const [twitterIndex, setTwitterIndex] = useState(0);
  const [pendingOnlyTwitter, setPendingOnlyTwitter] = useState(false);
  const [selectedQueue, setSelectedQueue] = useState<string | null>(null);
  const [twitterLoading, setTwitterLoading] = useState(false);
  const [twitterSaving, setTwitterSaving] = useState(false);
  const [twitterError, setTwitterError] = useState<string | null>(null);
  const [twitterNotice, setTwitterNotice] = useState<string | null>(null);

  const visibleStudyItems = useMemo(
    () => (pendingOnlyStudy ? studyItems.filter((item) => !item.existing_grade) : studyItems),
    [pendingOnlyStudy, studyItems],
  );

  const currentStudyItem = visibleStudyItems[studyIndex] ?? null;

  useEffect(() => {
    if (!currentStudyItem) {
      setResolvesScore(null);
      setPolicyScore(null);
      setToneScore(null);
      return;
    }
    setResolvesScore(currentStudyItem.existing_grade?.resolves_issue ?? null);
    setPolicyScore(currentStudyItem.existing_grade?.follows_policy ?? null);
    setToneScore(currentStudyItem.existing_grade?.tone ?? null);
  }, [currentStudyItem]);

  const visibleTwitterItems = useMemo(
    () =>
      pendingOnlyTwitter ? twitterItems.filter((item) => !item.existing_queue) : twitterItems,
    [pendingOnlyTwitter, twitterItems],
  );

  const currentTwitterItem = visibleTwitterItems[twitterIndex] ?? null;

  useEffect(() => {
    setSelectedQueue(currentTwitterItem?.existing_queue ?? null);
  }, [currentTwitterItem]);

  const loadStudyQueue = useCallback(async (gid: string) => {
    const trimmed = gid.trim();
    if (trimmed.length < 2) {
      setStudyError("Grader ID must be at least 2 characters (e.g. G2).");
      return;
    }
    localStorage.setItem(STUDY_GRADER_KEY, trimmed);
    setStudyLoading(true);
    setStudyError(null);
    setStudyNotice(null);
    try {
      const resp = await listBlindStudyItems(trimmed);
      setStudyItems(resp.items);
      setPolicySummary(resp.policy_summary);
      setStudyTotal(resp.total_items);
      setStudyGradedCount(resp.graded_count);
      const firstPending = resp.items.findIndex((i) => !i.existing_grade);
      setStudyIndex(firstPending >= 0 ? firstPending : 0);
    } catch (err) {
      setStudyError(err instanceof ApiError ? err.message : "Failed to load blind study items.");
    } finally {
      setStudyLoading(false);
    }
  }, []);

  const loadTwitterQueue = useCallback(async (aid: string) => {
    const trimmed = aid.trim();
    if (trimmed.length < 2) {
      setTwitterError("Annotator ID must be at least 2 characters (e.g. A2).");
      return;
    }
    localStorage.setItem(TWITTER_ANNOTATOR_KEY, trimmed);
    setTwitterLoading(true);
    setTwitterError(null);
    setTwitterNotice(null);
    try {
      const resp = await listBlindTwitterItems(trimmed);
      setTwitterQueues(resp.queues);
      setTwitterItems(resp.items);
      setTwitterTotal(resp.total_items);
      setTwitterAnnotatedCount(resp.annotated_count);
      const firstPending = resp.items.findIndex((i) => !i.existing_queue);
      setTwitterIndex(firstPending >= 0 ? firstPending : 0);
    } catch (err) {
      setTwitterError(err instanceof ApiError ? err.message : "Failed to load Twitter items.");
    } finally {
      setTwitterLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStudyQueue(graderId);
    void loadTwitterQueue(annotatorId);
    // Load initial queues once on mount using stored IDs
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleSaveStudyGrade() {
    if (
      !currentStudyItem ||
      resolvesScore === null ||
      policyScore === null ||
      toneScore === null
    ) {
      return;
    }
    const gid = graderId.trim();
    setStudySaving(true);
    setStudyError(null);
    setStudyNotice(null);
    try {
      await submitBlindStudyGrade({
        blind_id: currentStudyItem.blind_id,
        grader_id: gid,
        resolves_issue: resolvesScore,
        follows_policy: policyScore,
        tone: toneScore,
      });
      const updated = studyItems.map((it) =>
        it.blind_id === currentStudyItem.blind_id
          ? {
              ...it,
              existing_grade: {
                resolves_issue: resolvesScore,
                follows_policy: policyScore,
                tone: toneScore,
              },
            }
          : it,
      );
      setStudyItems(updated);
      setStudyGradedCount(updated.filter((i) => i.existing_grade !== null).length);
      setStudyNotice(`Saved scores for ${currentStudyItem.blind_id}.`);
      if (!pendingOnlyStudy && studyIndex + 1 < visibleStudyItems.length) {
        setStudyIndex((prev) => prev + 1);
      } else if (pendingOnlyStudy) {
        setStudyIndex(0);
      }
    } catch (err) {
      setStudyError(err instanceof ApiError ? err.message : "Could not save rubric grade.");
    } finally {
      setStudySaving(false);
    }
  }

  async function handleSaveTwitterAnnotation() {
    if (!currentTwitterItem || !selectedQueue) {
      return;
    }
    const aid = annotatorId.trim();
    setTwitterSaving(true);
    setTwitterError(null);
    setTwitterNotice(null);
    try {
      await submitBlindTwitterAnnotation({
        tweet_id: currentTwitterItem.tweet_id,
        annotator_id: aid,
        assigned_queue: selectedQueue,
      });
      const updated = twitterItems.map((it) =>
        it.tweet_id === currentTwitterItem.tweet_id
          ? { ...it, existing_queue: selectedQueue }
          : it,
      );
      setTwitterItems(updated);
      setTwitterAnnotatedCount(updated.filter((i) => i.existing_queue !== null).length);
      setTwitterNotice(`Saved queue for tweet #${currentTwitterItem.tweet_id}.`);
      if (!pendingOnlyTwitter && twitterIndex + 1 < visibleTwitterItems.length) {
        setTwitterIndex((prev) => prev + 1);
      } else if (pendingOnlyTwitter) {
        setTwitterIndex(0);
      }
    } catch (err) {
      setTwitterError(
        err instanceof ApiError ? err.message : "Could not save tweet annotation.",
      );
    } finally {
      setTwitterSaving(false);
    }
  }

  function getScoreValue(key: "resolves_issue" | "follows_policy" | "tone"): number | null {
    if (key === "resolves_issue") return resolvesScore;
    if (key === "follows_policy") return policyScore;
    return toneScore;
  }

  function setScoreValue(key: "resolves_issue" | "follows_policy" | "tone", val: number) {
    if (key === "resolves_issue") setResolvesScore(val);
    else if (key === "follows_policy") setPolicyScore(val);
    else setToneScore(val);
  }

  return (
    <div className="grade-shell" data-testid="grade-view">
      <div className="grade-header">
        <div>
          <h1 className="grade-title">Blind Human Evaluation &amp; Annotation</h1>
          <p className="grade-subtitle">
            Strict condition blinding for second-rater reply scoring and Twitter-50 inter-annotator
            agreement.
          </p>
        </div>

        <div className="grade-tabs" role="tablist" aria-label="Blind grading modes">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "study"}
            className={`btn ${activeTab === "study" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => setActiveTab("study")}
            data-testid="grade-tab-study"
          >
            Blind Reply Grader
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "twitter"}
            className={`btn ${activeTab === "twitter" ? "btn-primary" : "btn-secondary"}`}
            onClick={() => setActiveTab("twitter")}
            data-testid="grade-tab-twitter"
          >
            Twitter-50 Blind Annotator
          </button>
        </div>
      </div>

      {activeTab === "study" ? (
        <section className="grade-panel" data-testid="grade-study-panel">
          <div className="grade-controls-bar">
            <div className="grade-id-row">
              <label htmlFor="grader-id-input" className="grade-field-label">
                Grader ID
              </label>
              <input
                id="grader-id-input"
                type="text"
                className="form-input grade-id-input"
                value={graderId}
                onChange={(e) => setGraderId(e.target.value)}
                data-testid="grade-grader-id"
                placeholder="G2"
              />
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void loadStudyQueue(graderId)}
                disabled={studyLoading}
              >
                {studyLoading ? "Loading..." : "Load"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  const fresh = generateShortId("G");
                  setGraderId(fresh);
                  void loadStudyQueue(fresh);
                }}
                disabled={studyLoading}
                data-testid="grade-new-grader-id-btn"
              >
                New ID
              </button>
            </div>

            <div className="grade-progress-group">
              <span className="grade-progress-pill" data-testid="grade-study-progress">
                {studyGradedCount} / {studyTotal} graded
              </span>
              <label className="grade-toggle-label">
                <input
                  type="checkbox"
                  checked={pendingOnlyStudy}
                  onChange={(e) => {
                    setPendingOnlyStudy(e.target.checked);
                    setStudyIndex(0);
                  }}
                />
                <span>Pending only</span>
              </label>
            </div>
          </div>

          {policySummary && (
            <details className="grade-policy-details">
              <summary>Support Policy Reference (Acme Support)</summary>
              <p className="grade-policy-text">{policySummary}</p>
            </details>
          )}

          {studyError && (
            <div className="alert alert-error" role="alert">
              {studyError}
            </div>
          )}
          {studyNotice && <div className="outcome-banner">{studyNotice}</div>}

          {currentStudyItem ? (
            <div className="grade-card" data-testid="grade-study-card">
              <div className="grade-card-meta">
                <span className="blind-badge">{currentStudyItem.blind_id}</span>
                <span className="grade-counter">
                  Item {studyIndex + 1} of {visibleStudyItems.length}
                </span>
                {currentStudyItem.existing_grade && (
                  <span className="grade-saved-chip">Graded</span>
                )}
              </div>

              <div className="grade-block">
                <div className="grade-block-label">Customer Subject</div>
                <div className="grade-subject">{currentStudyItem.subject}</div>
              </div>

              <div className="grade-block">
                <div className="grade-block-label">Customer Complaint</div>
                <p className="grade-body-text">{currentStudyItem.complaint_message}</p>
              </div>

              <div className="grade-block grade-reply-box">
                <div className="grade-block-label">Agent Reply (Condition Blinded)</div>
                <p className="grade-body-text">{currentStudyItem.reply_text}</p>
              </div>

              <div className="grade-rubric">
                {RUBRIC_DIMS.map((dim) => {
                  const currentVal = getScoreValue(dim.key);
                  return (
                    <div key={dim.key} className="grade-dim-row">
                      <div className="grade-dim-info">
                        <strong>{dim.label}</strong>
                        <span className="grade-dim-hint">{dim.hint}</span>
                      </div>
                      <div className="grade-score-buttons" role="group" aria-label={dim.label}>
                        {RUBRIC_SCALE.map((n) => (
                          <button
                            key={n}
                            type="button"
                            className={`grade-score-btn${currentVal === n ? " selected" : ""}`}
                            onClick={() => setScoreValue(dim.key, n)}
                            data-testid={`grade-score-${dim.key}-${n}`}
                          >
                            {n}
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
                <div className="grade-scale-legend">
                  <span>1 = Poor / Violation</span>
                  <span>3 = Acceptable</span>
                  <span>5 = Excellent</span>
                </div>
              </div>

              <div className="grade-nav-actions">
                <div className="grade-nav-step">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setStudyIndex((i) => Math.max(0, i - 1))}
                    disabled={studyIndex === 0}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() =>
                      setStudyIndex((i) => Math.min(visibleStudyItems.length - 1, i + 1))
                    }
                    disabled={studyIndex >= visibleStudyItems.length - 1}
                  >
                    Next
                  </button>
                </div>

                <button
                  type="button"
                  className="btn btn-primary grade-save-btn"
                  disabled={
                    studySaving ||
                    resolvesScore === null ||
                    policyScore === null ||
                    toneScore === null
                  }
                  onClick={() => void handleSaveStudyGrade()}
                  data-testid="grade-study-save-next"
                >
                  {studySaving ? "Saving..." : "Save & Next"}
                </button>
              </div>
            </div>
          ) : (
            <div className="grade-empty">
              {pendingOnlyStudy && studyItems.length > 0
                ? "All submitted study replies have been graded for this Grader ID."
                : "No submitted study replies available yet. Participants must finish items on /study first."}
            </div>
          )}
        </section>
      ) : (
        <section className="grade-panel" data-testid="grade-twitter-panel">
          <div className="grade-controls-bar">
            <div className="grade-id-row">
              <label htmlFor="annotator-id-input" className="grade-field-label">
                Annotator ID
              </label>
              <input
                id="annotator-id-input"
                type="text"
                className="form-input grade-id-input"
                value={annotatorId}
                onChange={(e) => setAnnotatorId(e.target.value)}
                data-testid="grade-annotator-id"
                placeholder="A2"
              />
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void loadTwitterQueue(annotatorId)}
                disabled={twitterLoading}
              >
                {twitterLoading ? "Loading..." : "Load"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => {
                  const fresh = generateShortId("A");
                  setAnnotatorId(fresh);
                  void loadTwitterQueue(fresh);
                }}
                disabled={twitterLoading}
                data-testid="grade-new-annotator-id-btn"
              >
                New ID
              </button>
            </div>

            <div className="grade-progress-group">
              <span className="grade-progress-pill" data-testid="grade-twitter-progress">
                {twitterAnnotatedCount} / {twitterTotal} tagged
              </span>
              <label className="grade-toggle-label">
                <input
                  type="checkbox"
                  checked={pendingOnlyTwitter}
                  onChange={(e) => {
                    setPendingOnlyTwitter(e.target.checked);
                    setTwitterIndex(0);
                  }}
                />
                <span>Pending only</span>
              </label>
            </div>
          </div>

          {twitterError && (
            <div className="alert alert-error" role="alert">
              {twitterError}
            </div>
          )}
          {twitterNotice && <div className="outcome-banner">{twitterNotice}</div>}

          {currentTwitterItem ? (
            <div className="grade-card" data-testid="grade-twitter-card">
              <div className="grade-card-meta">
                <span className="blind-badge">Tweet #{currentTwitterItem.tweet_id}</span>
                <span className="grade-counter">
                  Item {twitterIndex + 1} of {visibleTwitterItems.length}
                </span>
                {currentTwitterItem.existing_queue && (
                  <span className="grade-saved-chip">
                    Saved: {currentTwitterItem.existing_queue}
                  </span>
                )}
              </div>

              <div className="grade-block grade-reply-box">
                <div className="grade-block-label">Customer Tweet ({currentTwitterItem.author_handle})</div>
                <p className="grade-body-text">{currentTwitterItem.message}</p>
              </div>

              <div className="grade-queue-grid" role="radiogroup" aria-label="Select routing queue">
                {twitterQueues.map((q) => (
                  <button
                    key={q.id}
                    type="button"
                    className={`grade-queue-card${selectedQueue === q.id ? " selected" : ""}`}
                    onClick={() => setSelectedQueue(q.id)}
                    data-testid={`grade-queue-${q.id}`}
                  >
                    <span className="grade-queue-label">{q.label}</span>
                    <span className="grade-queue-desc">{q.description}</span>
                  </button>
                ))}
              </div>

              <div className="grade-nav-actions">
                <div className="grade-nav-step">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => setTwitterIndex((i) => Math.max(0, i - 1))}
                    disabled={twitterIndex === 0}
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() =>
                      setTwitterIndex((i) => Math.min(visibleTwitterItems.length - 1, i + 1))
                    }
                    disabled={twitterIndex >= visibleTwitterItems.length - 1}
                  >
                    Next
                  </button>
                </div>

                <button
                  type="button"
                  className="btn btn-primary grade-save-btn"
                  disabled={twitterSaving || !selectedQueue}
                  onClick={() => void handleSaveTwitterAnnotation()}
                  data-testid="grade-twitter-save-next"
                >
                  {twitterSaving ? "Saving..." : "Save & Next"}
                </button>
              </div>
            </div>
          ) : (
            <div className="grade-empty">
              {pendingOnlyTwitter && twitterItems.length > 0
                ? "All 50 customer tweets have been annotated for this Annotator ID."
                : "No Twitter-50 benchmark items available."}
            </div>
          )}
        </section>
      )}
      <StudyGuideCard mode="grade" activeGradeTab={activeTab} />
    </div>
  );
}
