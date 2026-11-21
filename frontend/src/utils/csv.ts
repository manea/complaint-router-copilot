import type { StudyBlindedExportRow } from "../types";

export const BLINDED_CSV_HEADERS: ReadonlyArray<keyof StudyBlindedExportRow> = [
  "blind_id",
  "subject",
  "complaint_message",
  "reply_text",
  "rubric_resolves_issue",
  "rubric_follows_policy",
  "rubric_tone",
];

function escapeCsvCell(value: string): string {
  const needsQuotes = /[",\r\n]/.test(value);
  if (!needsQuotes) {
    return value;
  }
  return `"${value.replace(/"/g, '""')}"`;
}

/**
 * Serialize blinded user-study export rows to RFC-4180 CSV.
 * Intentionally omits any condition label so human graders remain blind.
 */
export function buildBlindedStudyCsv(rows: StudyBlindedExportRow[]): string {
  const headerLine = BLINDED_CSV_HEADERS.join(",");
  const dataLines = rows.map((row) =>
    BLINDED_CSV_HEADERS.map((col) => escapeCsvCell(String(row[col] ?? ""))).join(","),
  );
  return [headerLine, ...dataLines].join("\r\n") + "\r\n";
}

export function triggerCsvDownload(filename: string, csvText: string): void {
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
