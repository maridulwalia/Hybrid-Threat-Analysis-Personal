/**
 * frontend/lib/api.ts
 * ───────────────────
 * API client communicating strictly with the Node.js/Express gateway (:4000).
 * Never communicates directly with FastAPI.
 */

import {
  IncidentsListResponse,
  IncidentDetailResponse,
  StatsOverviewResponse,
  SystemHealthResponse,
  TriageStatus,
  DecisionOutput,
  AssistantDescribeResponse,
  FlowPredictionResult,
  FlowExplainResult,
} from './types';

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:4000';

async function safeFetch<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${endpoint}`;
  try {
    const res = await fetch(url, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...(options?.headers || {}),
      },
      cache: 'no-store',
    });

    if (!res.ok && res.status !== 207) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `HTTP error ${res.status}: ${res.statusText}`);
    }

    return await res.json();
  } catch (err: any) {
    console.warn(`[API] Error fetching ${endpoint}:`, err.message);
    throw err;
  }
}

export async function getSystemHealth(): Promise<SystemHealthResponse> {
  return safeFetch<SystemHealthResponse>('/api/health');
}

export interface IncidentFilterParams {
  page?: number;
  limit?: number;
  severity_tier?: string;
  primary_threat?: string;
  status?: string;
  min_risk?: number;
  max_risk?: number;
  min_confidence?: number;
  search?: string;
  sort_by?: string;
  order?: 'asc' | 'desc';
}

export async function getIncidents(params: IncidentFilterParams = {}): Promise<IncidentsListResponse> {
  const query = new URLSearchParams();
  if (params.page) query.set('page', params.page.toString());
  if (params.limit) query.set('limit', params.limit.toString());
  if (params.severity_tier) query.set('severity_tier', params.severity_tier);
  if (params.primary_threat) query.set('primary_threat', params.primary_threat);
  if (params.status) query.set('status', params.status);
  if (params.min_risk !== undefined && params.min_risk > 0) query.set('min_risk', params.min_risk.toString());
  if (params.max_risk !== undefined && params.max_risk < 100) query.set('max_risk', params.max_risk.toString());
  if (params.min_confidence !== undefined && params.min_confidence > 0) query.set('min_confidence', params.min_confidence.toString());
  if (params.search) query.set('search', params.search);
  if (params.sort_by) query.set('sort_by', params.sort_by);
  if (params.order) query.set('order', params.order);

  const qs = query.toString();
  return safeFetch<IncidentsListResponse>(`/api/incidents${qs ? `?${qs}` : ''}`);
}

export async function getIncidentById(id: number): Promise<IncidentDetailResponse> {
  return safeFetch<IncidentDetailResponse>(`/api/incidents/${id}`);
}

export async function updateIncidentStatus(id: number, status: TriageStatus): Promise<{ success: boolean; incident: any }> {
  return safeFetch<{ success: boolean; incident: any }>(`/api/incidents/${id}/status`, {
    method: 'PATCH',
    body: JSON.stringify({ status }),
  });
}

export async function submitAnalystFeedback(
  id: number,
  feedback: {
    verdict: string;
    analyst_severity_assessment?: string;
    notes?: string;
    analyst_id?: string;
  }
): Promise<{ success: boolean; feedback: any }> {
  return safeFetch<{ success: boolean; feedback: any }>(`/api/incidents/${id}/feedback`, {
    method: 'POST',
    body: JSON.stringify(feedback),
  });
}

export async function requestDecisionSupport(id: number, mode: 'llm' | 'fallback_only' = 'llm'): Promise<{ success: boolean; decision: DecisionOutput }> {
  return safeFetch<{ success: boolean; decision: DecisionOutput }>(`/api/incidents/${id}/decision`, {
    method: 'POST',
    body: JSON.stringify({ mode }),
  });
}

export async function getStatsOverview(): Promise<StatsOverviewResponse> {
  return safeFetch<StatsOverviewResponse>('/api/stats/overview');
}

export async function describeActivity(
  text: string,
  mode: 'llm' | 'fallback_only' = 'llm'
): Promise<AssistantDescribeResponse> {
  return safeFetch<AssistantDescribeResponse>('/api/assistant/describe', {
    method: 'POST',
    body: JSON.stringify({ text, mode }),
  });
}

export async function predictFlowRow(
  features: Record<string, number> | number[],
  destination_port?: number,
  row_id?: number
): Promise<FlowPredictionResult> {
  return safeFetch<FlowPredictionResult>('/api/flows/predict', {
    method: 'POST',
    body: JSON.stringify({ features, destination_port, row_id }),
  });
}

export async function explainFlowRow(
  features: Record<string, number> | number[],
  destination_port?: number,
  row_id?: number
): Promise<FlowExplainResult> {
  return safeFetch<FlowExplainResult>('/api/flows/explain', {
    method: 'POST',
    body: JSON.stringify({ features, destination_port, row_id }),
  });
}

