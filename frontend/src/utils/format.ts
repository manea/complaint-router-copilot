export function formatQueueLabel(queueId: string): string {
  return queueId
    .split("_")
    .filter(Boolean)
    .map((part) => (part === "and" ? "&" : part.charAt(0).toUpperCase() + part.slice(1)))
    .join(" ");
}

export function formatPct(prob: number): string {
  return `${Math.round(prob * 100)}%`;
}

export function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function formatDurationMs(ms: number): string {
  const clamped = Math.max(0, Math.round(ms));
  const seconds = (clamped / 1000).toFixed(1);
  return `${clamped.toLocaleString()} ms (${seconds}s)`;
}
