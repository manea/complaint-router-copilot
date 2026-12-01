export type PriorityLevel = "low" | "medium" | "high" | "critical";
export type TicketStatus = "open" | "needs_review" | "resolved" | "discarded";
export type DraftOutcome = "sent_unchanged" | "edited" | "discarded";

export interface TicketCreate {
  customer_id: string;
  subject: string;
  message: string;
  client_id: string;
  external_ref?: string | null;
}

export interface RouteDecision {
  queue: string;
  queue_probabilities: Record<string, number>;
  queue_confidence: number;
  priority: PriorityLevel;
  priority_score: number;
  priority_confidence: number;
  escalate: boolean;
  escalate_probability: number;
  needs_review: boolean;
  threshold_used: number;
  model_id: string;
  prompt_version: string;
  latency_ms: number;
  estimated_cost_usd: number;
  cache_hit: boolean;
  fallback_used: boolean;
}

export interface SimilarCase {
  case_id: string;
  subject: string;
  body_excerpt: string;
  resolution: string;
  queue: string;
  priority: string;
  similarity: number;
}

export interface PolicyViolation {
  rule_id: string;
  severity: "error" | "warning";
  extracted_value: string;
  policy_limit: string;
  message: string;
}

export interface DraftCheckItem {
  check_id: string;
  label: string;
  passed: boolean;
  probability: number;
  threshold: number;
  source: "jev" | "policy_code";
  detail: string | null;
}

export interface DraftCheckRequest {
  draft_text: string;
}

export interface DraftCheckResponse {
  ticket_id: string;
  draft_hash: string;
  all_passed: boolean;
  can_send: boolean;
  checks: DraftCheckItem[];
  policy_violations: PolicyViolation[];
  checked_at: string;
  model_id: string;
  prompt_version: string;
  latency_ms: number;
  estimated_cost_usd: number;
}

export interface DraftResponse {
  ticket_id: string;
  draft_text: string;
  draft_hash: string;
  similar_cases: SimilarCase[];
  check_result: DraftCheckResponse;
  model_id: string;
  prompt_version: string;
  generated_at: string;
}

export interface SendDraftRequest {
  draft_text: string;
  draft_hash: string;
  agent_id: string;
  discard: boolean;
}

export interface SendDraftResponse {
  ticket_id: string;
  status: TicketStatus;
  outcome: DraftOutcome;
  draft_hash: string;
  sent_at: string;
}

export interface ReviewDecisionRequest {
  approved_queue: string;
  reviewer_id: string;
  note?: string | null;
}

export interface TicketDetail {
  ticket_id: string;
  client_id: string;
  subject: string;
  message: string;
  status: TicketStatus;
  routing: RouteDecision;
  similar_cases: SimilarCase[];
  initial_draft_text: string | null;
  latest_draft_text: string | null;
  last_checked_hash: string | null;
  last_check_result: DraftCheckResponse | null;
  outcome: DraftOutcome | null;
  created_at: string;
  updated_at: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  provider_mode: "stub" | "live";
  live_key_configured: boolean;
  clients_loaded: string[];
  cases_indexed: number;
  detail: string | null;
}

export interface ClientSummary {
  client_id: string;
  display_name: string;
  queues: string[];
  confidence_threshold: number;
  draft_check_threshold: number;
  max_auto_refund_usd: number;
  max_supervisor_refund_usd: number;
  return_window_days: number;
  refund_processing_max_days: number;
}

export interface StudySessionCreate {
  participant_id: string;
  client_id: string;
  num_tickets: number;
}

export interface StudyItemOut {
  session_id: string;
  item_index: number;
  total_items: number;
  ticket_id: string;
  condition: "copilot" | "manual";
  subject: string;
  message: string;
  queue: string | null;
  priority: PriorityLevel | null;
  similar_cases: SimilarCase[];
  draft_text: string | null;
  draft_hash: string | null;
  check_result: DraftCheckResponse | null;
}

export interface StudySubmitRequest {
  item_index: number;
  reply_text: string;
  handling_time_ms: number;
  draft_hash?: string | null;
}

export interface StudySessionStatus {
  session_id: string;
  participant_id: string;
  order: "copilot_first" | "manual_first";
  completed_items: number;
  total_items: number;
  done: boolean;
}

export interface StudyBlindedExportRow {
  blind_id: string;
  subject: string;
  complaint_message: string;
  reply_text: string;
  rubric_resolves_issue: string;
  rubric_follows_policy: string;
  rubric_tone: string;
}

export interface BlindStudyGradeScores {
  resolves_issue: number;
  follows_policy: number;
  tone: number;
}

export interface BlindStudyGradeItem {
  blind_id: string;
  subject: string;
  complaint_message: string;
  reply_text: string;
  existing_grade: BlindStudyGradeScores | null;
}

export interface BlindStudyGradeListResponse {
  grader_id: string;
  total_items: number;
  graded_count: number;
  policy_summary: string;
  items: BlindStudyGradeItem[];
}

export interface BlindStudyGradeRequest {
  blind_id: string;
  grader_id: string;
  resolves_issue: number;
  follows_policy: number;
  tone: number;
}

export interface BlindStudyGradeResponse {
  blind_id: string;
  grader_id: string;
  resolves_issue: number;
  follows_policy: number;
  tone: number;
  graded_at: string;
}

export interface BlindTwitterQueueOption {
  id: string;
  label: string;
  description: string;
}

export interface BlindTwitterItem {
  tweet_id: string;
  author_handle: string;
  message: string;
  existing_queue: string | null;
}

export interface BlindTwitterListResponse {
  annotator_id: string;
  total_items: number;
  annotated_count: number;
  queues: BlindTwitterQueueOption[];
  items: BlindTwitterItem[];
}

export interface BlindTwitterAnnotateRequest {
  tweet_id: string;
  annotator_id: string;
  assigned_queue: string;
}

export interface BlindTwitterAnnotateResponse {
  tweet_id: string;
  annotator_id: string;
  assigned_queue: string;
  annotated_at: string;
}

export interface StudyAdminSummary {
  total_sessions: number;
  completed_sessions: number;
  completed_items: number;
  total_items: number;
  study_graders_count: number;
  study_grades_submitted: number;
  twitter_annotators_count: number;
  twitter_annotations_submitted: number;
}
