import { NavLink } from "react-router-dom";
import type { ClientSummary, HealthResponse } from "../types";

interface TopNavProps {
  clients: ClientSummary[];
  selectedClientId: string;
  onSelectClient: (clientId: string) => void;
  health: HealthResponse | null;
  healthError: string | null;
  needsReviewCount: number;
  onOpenNewTicket: () => void;
}

export function TopNav({
  clients,
  selectedClientId,
  onSelectClient,
  health,
  healthError,
  needsReviewCount,
  onOpenNewTicket,
}: TopNavProps) {
  const healthStatusClass = healthError
    ? "error"
    : health?.status === "ok"
      ? "ok"
      : health?.status === "degraded"
        ? "degraded"
        : "";

  const healthLabel = healthError
    ? "API Offline"
    : health
      ? `${health.status.toUpperCase()} · ${health.provider_mode} · ${health.cases_indexed} cases`
      : "Checking API...";

  return (
    <header className="top-nav">
      <div className="nav-brand-group">
        <NavLink to="/" className="nav-brand">
          <span className="brand-mark" aria-hidden="true">
            CR
          </span>
          <span className="brand-title">Complaint Router &amp; Agent Copilot</span>
        </NavLink>

        <div className="client-switcher">
          <label htmlFor="client-switcher-select">Client</label>
          <select
            id="client-switcher-select"
            className="client-select"
            value={selectedClientId}
            onChange={(e) => onSelectClient(e.target.value)}
            disabled={clients.length === 0}
            data-testid="client-switcher"
          >
            {clients.length === 0 ? (
              <option value="">Loading clients...</option>
            ) : (
              clients.map((client) => (
                <option key={client.client_id} value={client.client_id}>
                  {client.display_name} ({client.client_id})
                </option>
              ))
            )}
          </select>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Primary navigation">
        <NavLink to="/" end className={({ isActive }) => `nav-tab${isActive ? " active" : ""}`}>
          Agent Workspace
        </NavLink>
        <NavLink
          to="/review"
          className={({ isActive }) => `nav-tab${isActive ? " active" : ""}`}
          data-testid="nav-review-tab"
        >
          <span>Review Queue</span>
          <span
            className={`tab-count-badge${needsReviewCount > 0 ? " has-items" : ""}`}
            data-testid="review-count-badge"
          >
            {needsReviewCount}
          </span>
        </NavLink>
        <NavLink
          to="/study"
          className={({ isActive }) => `nav-tab${isActive ? " active" : ""}`}
          data-testid="nav-study-tab"
        >
          Study Mode
        </NavLink>
        <NavLink
          to="/grade"
          className={({ isActive }) => `nav-tab${isActive ? " active" : ""}`}
          data-testid="nav-grade-tab"
        >
          Blind Grading
        </NavLink>
      </nav>

      <div className="nav-actions">
        <span
          className={`health-pill ${healthStatusClass}`}
          data-testid="health-badge"
          title={health?.detail ?? healthError ?? "Backend service status"}
        >
          <span className="status-dot" aria-hidden="true" />
          <span>{healthLabel}</span>
        </span>

        <button
          type="button"
          className="btn btn-primary"
          onClick={onOpenNewTicket}
          data-testid="open-new-ticket-btn"
        >
          + New Complaint
        </button>
      </div>
    </header>
  );
}
