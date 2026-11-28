/**
 * frontend/lib/types.ts
 * ─────────────────────
 * TypeScript types matching Operational Serving Schema v1.1 and Express Gateway API.
 */

export interface SubScores {
  c_ml_contrib: number;
  sev_contrib: number;
  vol_contrib: number;
  rule_contrib: number;
}

export type TriageStatus = 'NEW' | 'IN_REVIEW' | 'MITIGATED' | 'FALSE_POSITIVE';

export interface DecisionClaim {
  claim_id: string;
  text: string;
  citations: string[];
}

export interface DecisionAction {
  action_id: string;
  priority: 'IMMEDIATE' | 'HIGH' | 'MEDIUM' | 'LOW';
  action_text: string;
  citations: string[];
}

export interface DecisionOutput {
  incident_id: number;
  insufficient_evidence: boolean;
  assessment_summary: {
    text: string;
    citations: string[];
  };
  primary_hypothesis: {
    attack_category: string;
    confidence: number;
    rationale: string;
    citations: string[];
  };
  confidence_and_caveats: {
    confidence_level: 'HIGH' | 'MEDIUM' | 'LOW';
    caveats: string[];
    citations: string[];
  };
  grounded_claims: DecisionClaim[];
  recommended_actions: DecisionAction[];
}

export interface OperationalIncident {
  _id?: string;
  schema_version: string;
  incident_id: number;
  representative_flow_row_id?: number | null;
  source_ip: string;
  destination_ip: string;
  destination_port: number;
  start_time: number;
  end_time: number;
  duration_s: number;
  flow_count: number;
  flow_count_cap_note: string;
  primary_threat: string;
  severity_tier: string;
  severity_value: number;
  mean_ml_confidence: number;
  mean_p_attack: number;
  has_rule_hit: boolean;
  shap_top_features?: Array<{ feature: string; value: number; contribution: number }> | null;
  risk_score: number;
  sub_scores: SubScores;
  triage_status: TriageStatus;
  decision_output?: DecisionOutput | null;
  created_at?: string;
  updated_at?: string;
}

export interface AnalystFeedbackItem {
  _id?: string;
  incident_id: number;
  analyst_id: string;
  verdict: 'CONFIRMED_ATTACK' | 'FALSE_POSITIVE' | 'INCONCLUSIVE' | 'POLICY_VIOLATION';
  analyst_severity_assessment: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'INFO';
  notes: string;
  timestamp: string;
}

export interface IncidentsListResponse {
  success: boolean;
  total: number;
  page: number;
  limit: number;
  total_pages: number;
  incidents: OperationalIncident[];
  error?: string;
}

export interface IncidentDetailResponse {
  success: boolean;
  incident: OperationalIncident;
  feedback: AnalystFeedbackItem[];
  error?: string;
}

export interface StatsOverviewData {
  total_incidents: number;
  high_risk_incidents: number;
  critical_or_high_tier_incidents: number;
  average_risk_score: number;
  max_risk_score: number;
  by_severity_tier: Record<string, number>;
  by_triage_status: Record<string, number>;
  top_primary_threats: Array<{ threat: string; count: number }>;
}

export interface StatsOverviewResponse {
  success: boolean;
  data: StatsOverviewData;
  error?: string;
}

export interface SystemHealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  mongo: 'connected' | 'disconnected';
  mlService: {
    status?: string;
    service?: string;
    memory_rss_mb?: number;
    gemini_model?: string;
    error?: string;
  } | null;
}

export interface AssistantCandidate {
  label: string;
  rationale: string;
  citations: string[];
}

export interface AssistantAction {
  action_text: string;
  phase: string;
  knowledge_citations: string[];
}

export interface AssistantDescribeResponse {
  verdict_category: 'consistent_with_known_pattern' | 'insufficient_detail' | 'no_known_pattern_matched';
  candidates: AssistantCandidate[];
  extracted_entities: Record<string, { field: string; value: string | number; treat_as?: string }>;
  checks_to_run_next: string[];
  recommended_actions: AssistantAction[];
  knowledge_chunks: Record<string, {
    chunk_id: string;
    technique_id: string;
    technique_name: string;
    section_type: string;
    source_url: string;
    is_generic: boolean;
    text: string;
  }>;
  fixed_caveat: string;
  generation_mode: 'llm' | 'keyword_fallback' | 'template_fallback';
  model_id: string;
}

export interface FlowPredictionResult {
  row_id?: number | null;
  predicted_class: string;
  confidence: number;
  runner_up_class: string;
  runner_up_confidence: number;
  margin_caveat: boolean;
  p_attack: number;
  r104_flag: boolean;
  is_flagged: boolean;
}

export interface FlowExplainResult {
  row_id?: number | null;
  predicted_class: string;
  confidence: number;
  shap_top_5: {
    class_index: number;
    top_positive_contributions: Array<{ feature: string; attribution: number; direction: string }>;
    top_negative_contributions: Array<{ feature: string; attribution: number; direction: string }>;
  };
}

