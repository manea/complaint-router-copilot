import { useCallback, useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { ApiError, fetchClients, fetchHealth, listTickets } from "./api";
import { GradeView } from "./components/GradeView";
import { NewTicketModal } from "./components/NewTicketModal";
import { ReviewQueueView } from "./components/ReviewQueueView";
import { StudyView } from "./components/StudyView";
import { TopNav } from "./components/TopNav";
import { WorkspaceView } from "./components/WorkspaceView";
import type { ClientSummary, HealthResponse, TicketDetail } from "./types";

const PRIORITY_RANK: Record<string, number> = {
  critical: 0,
  high: 1,
  medium: 2,
  low: 3,
};

function sortTicketsByPriority(items: TicketDetail[]): TicketDetail[] {
  return [...items].sort((a, b) => {
    const pa = PRIORITY_RANK[a.routing.priority] ?? 9;
    const pb = PRIORITY_RANK[b.routing.priority] ?? 9;
    if (pa !== pb) return pa - pb;
    return a.created_at.localeCompare(b.created_at);
  });
}

export function App() {
  const navigate = useNavigate();
  const location = useLocation();

  const [clients, setClients] = useState<ClientSummary[]>([]);
  const [selectedClientId, setSelectedClientId] = useState<string>("acme_support");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [tickets, setTickets] = useState<TicketDetail[]>([]);
  const [ticketsLoading, setTicketsLoading] = useState<boolean>(true);
  const [ticketsError, setTicketsError] = useState<string | null>(null);
  const [selectedTicketId, setSelectedTicketId] = useState<string | null>(null);

  const [isNewTicketOpen, setIsNewTicketOpen] = useState(false);

  const loadSystemMeta = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealthError(err instanceof ApiError ? err.message : "Backend API unreachable");
    }

    try {
      const loadedClients = await fetchClients();
      setClients(loadedClients);
      setSelectedClientId((prev) => {
        if (loadedClients.some((c) => c.client_id === prev)) {
          return prev;
        }
        return loadedClients[0]?.client_id ?? prev;
      });
    } catch {
      // Health badge already surfaces connectivity issue
    }
  }, []);

  const refreshTickets = useCallback(async (clientId: string) => {
    if (!clientId) return;
    setTicketsLoading(true);
    setTicketsError(null);
    try {
      const loaded = await listTickets({ client_id: clientId });
      setTickets(sortTicketsByPriority(loaded));
    } catch (err) {
      setTicketsError(err instanceof ApiError ? err.message : "Failed to load tickets.");
    } finally {
      setTicketsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSystemMeta();
    const timer = window.setInterval(() => {
      void fetchHealth()
        .then((h) => {
          setHealth(h);
          setHealthError(null);
        })
        .catch(() => {
          setHealthError("Backend API unreachable");
        });
    }, 30_000);
    return () => window.clearInterval(timer);
  }, [loadSystemMeta]);

  useEffect(() => {
    void refreshTickets(selectedClientId);
  }, [selectedClientId, refreshTickets]);

  const activeClient = useMemo(
    () => clients.find((c) => c.client_id === selectedClientId) ?? null,
    [clients, selectedClientId],
  );

  const needsReviewCount = useMemo(
    () => tickets.filter((t) => t.routing.needs_review).length,
    [tickets],
  );

  const handleTicketUpdated = useCallback((updated: TicketDetail) => {
    setTickets((prev) => {
      const exists = prev.some((t) => t.ticket_id === updated.ticket_id);
      const next = exists
        ? prev.map((t) => (t.ticket_id === updated.ticket_id ? updated : t))
        : [updated, ...prev];
      return sortTicketsByPriority(next);
    });
  }, []);

  const handleTicketCreated = useCallback(
    (created: TicketDetail) => {
      if (created.client_id !== selectedClientId) {
        setSelectedClientId(created.client_id);
      } else {
        handleTicketUpdated(created);
      }
      setSelectedTicketId(created.ticket_id);
      if (location.pathname === "/study") {
        navigate("/");
      }
    },
    [selectedClientId, handleTicketUpdated, location.pathname, navigate],
  );

  return (
    <div className="app-shell">
      <TopNav
        clients={clients}
        selectedClientId={selectedClientId}
        onSelectClient={(id) => {
          setSelectedClientId(id);
          setSelectedTicketId(null);
        }}
        health={health}
        healthError={healthError}
        needsReviewCount={needsReviewCount}
        onOpenNewTicket={() => setIsNewTicketOpen(true)}
      />

      <main className="app-main">
        <Routes>
          <Route
            path="/"
            element={
              <WorkspaceView
                activeClient={activeClient}
                tickets={tickets}
                loading={ticketsLoading}
                error={ticketsError}
                selectedTicketId={selectedTicketId}
                onSelectTicket={setSelectedTicketId}
                onRefresh={() => refreshTickets(selectedClientId)}
                onTicketUpdated={handleTicketUpdated}
                onOpenNewTicket={() => setIsNewTicketOpen(true)}
              />
            }
          />
          <Route
            path="/review"
            element={
              <ReviewQueueView
                activeClient={activeClient}
                tickets={tickets}
                loading={ticketsLoading}
                error={ticketsError}
                onRefresh={() => refreshTickets(selectedClientId)}
                onTicketUpdated={handleTicketUpdated}
                onSelectTicketForWorkspace={(ticketId) => setSelectedTicketId(ticketId)}
                onOpenNewTicket={() => setIsNewTicketOpen(true)}
              />
            }
          />
          <Route
            path="/study"
            element={<StudyView clients={clients} defaultClientId={selectedClientId} />}
          />
          <Route path="/grade" element={<GradeView />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>

      <NewTicketModal
        isOpen={isNewTicketOpen}
        clients={clients}
        defaultClientId={selectedClientId}
        onClose={() => setIsNewTicketOpen(false)}
        onCreated={handleTicketCreated}
      />
    </div>
  );
}
