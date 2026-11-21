import type { DraftCheckResponse } from "../types";
import { formatPct } from "../utils/format";

export type CheckBannerState =
  | "idle"
  | "stale"
  | "checking"
  | "fresh_pass"
  | "fresh_blocked"
  | "too_short"
  | "error";

interface DraftChecksPanelProps {
  checkResult: DraftCheckResponse | null;
  bannerState: CheckBannerState;
  errorMessage?: string | null;
}

export function DraftChecksPanel({
  checkResult,
  bannerState,
  errorMessage,
}: DraftChecksPanelProps) {
  const isStaleOrChecking = bannerState === "stale" || bannerState === "checking";

  let statusClass = "check-status-bar";
  let statusText = "Generate a draft or type at least 5 characters to run verification checks.";

  if (bannerState === "checking") {
    statusClass += " checking";
    statusText = "Checking...";
  } else if (bannerState === "stale") {
    statusClass += " stale";
    statusText = "Checks stale — waiting for re-check...";
  } else if (bannerState === "too_short") {
    statusClass += " stale";
    statusText = "Draft too short — enter at least 5 characters to verify.";
  } else if (bannerState === "error") {
    statusClass += " blocked";
    statusText = errorMessage || "Verification check failed.";
  } else if (bannerState === "fresh_blocked") {
    statusClass += " blocked";
    statusText = "Policy guard violation detected — Send disabled until fixed.";
  } else if (bannerState === "fresh_pass" && checkResult) {
    statusClass += " fresh";
    statusText = checkResult.all_passed
      ? "All 5 checks verified — badges match current text."
      : "Policy guard passed — Jev warnings noted (badges match current text).";
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "10px" }}>
      <div className={statusClass} data-testid="check-status-banner" role="status" aria-live="polite">
        <span>{statusText}</span>
        {checkResult && (
          <span className="mono" style={{ fontSize: "11px" }} title={checkResult.draft_hash}>
            hash:{checkResult.draft_hash.slice(0, 8)}
          </span>
        )}
      </div>

      {checkResult && checkResult.policy_violations.length > 0 && (
        <div className="violations-box" data-testid="policy-violations-box" role="alert">
          <div className="violations-title">
            Deterministic Policy Guard Violations ({checkResult.policy_violations.length})
          </div>
          {checkResult.policy_violations.map((v, idx) => (
            <div className="violation-entry" key={`${v.rule_id}-${idx}`}>
              <strong>
                {v.rule_id} ({v.extracted_value} vs limit {v.policy_limit})
              </strong>
              <span>{v.message}</span>
            </div>
          ))}
        </div>
      )}

      {checkResult && (
        <div
          className={`checks-list${isStaleOrChecking ? " stale" : ""}`}
          data-testid="draft-checks-list"
        >
          {checkResult.checks.map((item) => {
            const isPolicyCode = item.source === "policy_code";
            const itemClass = item.passed
              ? "check-item passed"
              : isPolicyCode
                ? "check-item policy-failed"
                : "check-item failed";

            return (
              <div
                key={item.check_id}
                className={itemClass}
                data-testid={`check-badge-${item.check_id}`}
                data-source={item.source}
                data-passed={String(item.passed)}
              >
                <div className="check-item-main">
                  <div className="badge-row">
                    <span className="check-item-label">{item.label}</span>
                    <span className="badge badge-neutral">
                      {isPolicyCode ? "Policy Code" : "Jev"}
                    </span>
                  </div>
                  {item.detail && <span className="check-item-detail">{item.detail}</span>}
                </div>
                <div className="check-item-score">
                  <span
                    className={`badge ${
                      item.passed
                        ? "badge-ok"
                        : isPolicyCode
                          ? "badge-escalate"
                          : "badge-review"
                    }`}
                  >
                    {item.passed ? "PASS" : isPolicyCode ? "BLOCKED" : "WARN"}
                  </span>
                  <span className="mono" style={{ fontSize: "11.5px", color: "var(--text-muted)" }}>
                    {isPolicyCode
                      ? item.passed
                        ? "100% guard"
                        : "0% guard"
                      : `${formatPct(item.probability)} / ${formatPct(item.threshold)}`}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
