import { useEffect, useState } from "react";

interface StudyGuideCardProps {
  mode: "study" | "grade";
  autoMinimize?: boolean;
  activeGradeTab?: "study" | "twitter";
}

const DEMO_REPLY_TEXT =
  "Sorry for the duplicate $85 charge. Please confirm your invoice ID so we can refund it in 5-10 business days.";

const STUDY_STEPS = [
  {
    title: "1. Read the complaint & mode",
    caption: "Half show AI Copilot draft + checks; half have a blank box (Manual).",
  },
  {
    title: "2. Write or refine your reply",
    caption: "Address the customer's issue politely while respecting refund & SLA limits.",
  },
  {
    title: "3. Submit & save automatically",
    caption: "Click Submit Reply & Next for all 6 items (~4 min total).",
  },
];

export function StudyGuideCard({
  mode,
  autoMinimize = false,
  activeGradeTab = "study",
}: StudyGuideCardProps) {
  const [minimized, setMinimized] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [paused, setPaused] = useState(false);
  const [typedLen, setTypedLen] = useState(DEMO_REPLY_TEXT.length);
  const [gradeDemoPhase, setGradeDemoPhase] = useState(0);

  useEffect(() => {
    if (autoMinimize) {
      setMinimized(true);
    }
  }, [autoMinimize]);

  // Cycle study demo steps smoothly
  useEffect(() => {
    if (minimized || paused || mode !== "study") {
      return;
    }
    const id = window.setInterval(() => {
      setStepIdx((prev) => (prev + 1) % STUDY_STEPS.length);
    }, 3600);
    return () => window.clearInterval(id);
  }, [minimized, paused, mode]);

  // Cycle grade demo phase cleanly
  useEffect(() => {
    if (minimized || paused || mode !== "grade") {
      return;
    }
    const id = window.setInterval(() => {
      setGradeDemoPhase((prev) => (prev + 1) % 2);
    }, 2800);
    return () => window.clearInterval(id);
  }, [minimized, paused, mode]);

  // Progressive typewriter animation during Step 2
  useEffect(() => {
    if (minimized || mode !== "study") {
      return;
    }
    if (stepIdx !== 1) {
      setTypedLen(stepIdx === 2 ? DEMO_REPLY_TEXT.length : 0);
      return;
    }
    setTypedLen(14);
    const id = window.setInterval(() => {
      setTypedLen((prev) => {
        if (prev >= DEMO_REPLY_TEXT.length) {
          return DEMO_REPLY_TEXT.length;
        }
        return prev + 4;
      });
    }, 65);
    return () => window.clearInterval(id);
  }, [stepIdx, minimized, mode]);

  const activeStudyStep = STUDY_STEPS[stepIdx] ?? {
    title: "1. Read the complaint & mode",
    caption: "Half show AI Copilot draft + checks; half have a blank box (Manual).",
  };

  if (minimized) {
    return (
      <button
        type="button"
        className="floating-guide-pill"
        onClick={() => setMinimized(false)}
        data-testid="floating-guide-pill"
        aria-label="Open quick interactive guide"
      >
        <span className="guide-pill-dot" aria-hidden="true" />
        <span>How it works</span>
      </button>
    );
  }

  return (
    <aside
      className="floating-guide-card"
      data-testid="floating-guide-card"
      aria-label="Quick study instructions and animated example"
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
    >
      <div className="floating-guide-header">
        <div>
          <span className="guide-eyebrow">
            {mode === "study" ? "Study Quick Guide (~4 min)" : "Blind Evaluation Guide"}
          </span>
          <h2 className="guide-heading">
            {mode === "study"
              ? "What we ask you to do"
              : activeGradeTab === "study"
                ? "How Blind Reply Grading works"
                : "How Twitter-50 Tagging works"}
          </h2>
        </div>
        <button
          type="button"
          className="guide-close-btn"
          onClick={() => setMinimized(true)}
          aria-label="Minimize guide card"
          title="Minimize guide"
        >
          ×
        </button>
      </div>

      {mode === "study" ? (
        <>
          <ol className="guide-bullets">
            <li>
              Your <strong>Participant ID</strong> is auto-generated — press{" "}
              <strong>Start Study Session</strong>.
            </li>
            <li>
              Answer <strong>6 real complaints</strong> (3 with <strong>AI Copilot</strong>{" "}
              draft, 3 <strong>Manual</strong> blank).
            </li>
            <li>
              Reply clearly &amp; politely, then press <strong>Submit Reply &amp; Next</strong>.
            </li>
          </ol>

          <div className="guide-demo-box" aria-live="polite">
            <div className="guide-demo-top">
              <span className="guide-step-title">{activeStudyStep.title}</span>
              <div className="guide-step-dots" role="tablist" aria-label="Demo steps">
                {STUDY_STEPS.map((s, idx) => (
                  <button
                    key={s.title}
                    type="button"
                    className={`guide-dot${idx === stepIdx ? " active" : ""}`}
                    onClick={() => setStepIdx(idx)}
                    aria-label={`Show step ${idx + 1}`}
                  />
                ))}
              </div>
            </div>

            <div className="guide-demo-stage">
              <div className="guide-mini-header">
                <span className="guide-mini-ticket">Duplicate $85 invoice charge</span>
                <span className={`guide-mini-mode ${stepIdx === 0 ? "pulse" : ""}`}>
                  {stepIdx === 0 ? "Copilot <-> Manual" : "00:18.4"}
                </span>
              </div>

              {stepIdx === 0 && (
                <div className="guide-split-preview">
                  <div className="guide-preview-pill copilot">
                    <strong>Copilot item</strong>
                    <span>Pre-filled draft + top-3 similar cases</span>
                  </div>
                  <div className="guide-preview-pill manual">
                    <strong>Manual item</strong>
                    <span>Write from scratch (blank reply box)</span>
                  </div>
                </div>
              )}

              {stepIdx === 1 && (
                <div className="guide-typewriter-box">
                  <div className="guide-typewriter-text">
                    {DEMO_REPLY_TEXT.slice(0, typedLen)}
                    <span className="guide-cursor" aria-hidden="true" />
                  </div>
                  <div className="guide-check-row">
                    <span className={`guide-check-chip${typedLen > 25 ? " lit" : ""}`}>
                      Issue ✓
                    </span>
                    <span className={`guide-check-chip${typedLen > 60 ? " lit" : ""}`}>
                      Policy ✓
                    </span>
                    <span className={`guide-check-chip${typedLen > 90 ? " lit" : ""}`}>
                      Tone ✓
                    </span>
                  </div>
                </div>
              )}

              {stepIdx === 2 && (
                <div className="guide-submit-preview">
                  <div className="guide-submit-mock pulse">Submit Reply &amp; Next ✓</div>
                  <div className="guide-progress-track">
                    <div className="guide-progress-fill" />
                  </div>
                  <div className="guide-progress-caption">
                    Item 1/6 → 6/6 Saved automatically on server
                  </div>
                </div>
              )}
            </div>

            <p className="guide-demo-caption">{activeStudyStep.caption}</p>
          </div>
        </>
      ) : activeGradeTab === "study" ? (
        <>
          <ol className="guide-bullets">
            <li>
              Read the customer complaint and the <strong>condition-blinded</strong> reply.
            </li>
            <li>
              Tap <strong>1–5</strong> for <strong>Resolves Issue</strong>,{" "}
              <strong>Follows Policy</strong>, and <strong>Tone</strong>.
            </li>
            <li>
              Tap <strong>Save &amp; Next</strong> — progress saves after every item.
            </li>
          </ol>

          <div className="guide-demo-box">
            <div className="guide-demo-top">
              <span className="guide-step-title">
                {gradeDemoPhase === 0 ? "1. Tap 1-5 rubric scores" : "2. Save & auto-advance"}
              </span>
              <span className="guide-mini-mode">Zero AI/Manual label</span>
            </div>
            <div className="guide-demo-stage">
              <div className="guide-mini-rubric">
                {["Resolves", "Policy", "Tone"].map((label, rIdx) => (
                  <div key={label} className="guide-mini-rubric-row">
                    <span>{label}</span>
                    <div className="guide-mini-nums">
                      {[1, 2, 3, 4, 5].map((n) => {
                        const target = rIdx === 2 ? 4 : 5;
                        const active = n === target;
                        return (
                          <span
                            key={n}
                            className={`guide-mini-num${active ? " active" : ""}${
                              active && gradeDemoPhase === 0 ? " pulse" : ""
                            }`}
                          >
                            {n}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
              {gradeDemoPhase === 1 && (
                <div className="guide-saved-banner">BLIND-XXXX Saved ✓ → Loading next item</div>
              )}
            </div>
          </div>
        </>
      ) : (
        <>
          <ol className="guide-bullets">
            <li>Read the real customer tweet (labels hidden &amp; shuffled).</li>
            <li>Tap the best matching support queue from the 8 choices.</li>
            <li>
              Tap <strong>Save &amp; Next</strong> to advance across all 50 tweets.
            </li>
          </ol>

          <div className="guide-demo-box">
            <div className="guide-demo-top">
              <span className="guide-step-title">
                {gradeDemoPhase === 0 ? "1. Pick 1 of 8 queues" : "2. Save & next tweet"}
              </span>
              <span className="guide-mini-mode">Shuffled tweets</span>
            </div>
            <div className="guide-demo-stage">
              <div className="guide-mini-tweet">
                &ldquo;Order was wrong AND they charged my credit card twice...&rdquo;
              </div>
              <div className="guide-split-preview">
                <div
                  className={`guide-preview-pill copilot${gradeDemoPhase === 0 ? " pulse" : ""}`}
                >
                  <strong>Billing &amp; Payments ✓</strong>
                  <span>Selected queue</span>
                </div>
                <div className="guide-preview-pill manual">
                  <strong>Technical Support</strong>
                  <span>Other queues</span>
                </div>
              </div>
              {gradeDemoPhase === 1 && (
                <div className="guide-saved-banner">Tweet Saved ✓ → Next tweet</div>
              )}
            </div>
          </div>
        </>
      )}

      <div className="floating-guide-footer">
        <button
          type="button"
          className="btn btn-secondary guide-dismiss-btn"
          onClick={() => setMinimized(true)}
        >
          Got it, minimize
        </button>
      </div>
    </aside>
  );
}
