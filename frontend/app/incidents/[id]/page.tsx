'use client';

import React, { useEffect, useState, use } from 'react';
import Link from 'next/link';
import {
  getIncidentById,
  updateIncidentStatus,
  submitAnalystFeedback,
  requestDecisionSupport,
} from '../../../lib/api';
import {
  OperationalIncident,
  AnalystFeedbackItem,
  TriageStatus,
  DecisionOutput,
} from '../../../lib/types';
import { SeverityBadge } from '../../../components/SeverityBadge';
import { RiskScoreBar } from '../../../components/RiskScoreBar';
import { StatusBadge } from '../../../components/StatusBadge';
import { ErrorBanner } from '../../../components/ErrorBanner';
import { LoadingSkeleton } from '../../../components/LoadingSkeleton';

interface PageProps {
  params: Promise<{ id: string }>;
}

export default function IncidentDetailPage({ params }: PageProps) {
  const resolvedParams = use(params);
  const incidentId = parseInt(resolvedParams.id, 10);

  const [incident, setIncident] = useState<OperationalIncident | null>(null);
  const [feedback, setFeedback] = useState<AnalystFeedbackItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Status updating state
  const [statusUpdating, setStatusUpdating] = useState(false);

  // Decision generation state
  const [decisionLoading, setDecisionLoading] = useState(false);
  const [decisionError, setDecisionError] = useState<string | null>(null);

  // Analyst feedback form state
  const [verdict, setVerdict] = useState<string>('CONFIRMED_ATTACK');
  const [feedbackSeverity, setFeedbackSeverity] = useState<string>('HIGH');
  const [notes, setNotes] = useState<string>('');
  const [submittingFeedback, setSubmittingFeedback] = useState(false);

  const loadIncident = () => {
    setLoading(true);
    setError(null);
    getIncidentById(incidentId)
      .then((data) => {
        if (data.success && data.incident) {
          setIncident(data.incident);
          setFeedback(data.feedback || []);
        } else {
          setError(data.error || `Incident #${incidentId} not found.`);
        }
      })
      .catch((err) => {
        setError(err.message || 'Failed to communicate with Express gateway.');
      })
      .finally(() => {
        setLoading(false);
      });
  };

  useEffect(() => {
    loadIncident();
  }, [incidentId]);

  const handleStatusChange = async (newStatus: TriageStatus) => {
    if (!incident) return;
    setStatusUpdating(true);
    try {
      const res = await updateIncidentStatus(incidentId, newStatus);
      if (res.success) {
        setIncident({ ...incident, triage_status: newStatus });
      }
    } catch (err: any) {
      alert(`Failed to update status: ${err.message}`);
    } finally {
      setStatusUpdating(false);
    }
  };

  const handleGenerateDecision = async () => {
    if (!incident) return;
    setDecisionLoading(true);
    setDecisionError(null);
    try {
      const res = await requestDecisionSupport(incidentId, 'llm');
      if (res.success && res.decision) {
        setIncident({ ...incident, decision_output: res.decision });
      } else {
        setDecisionError('Failed to generate decision recommendation.');
      }
    } catch (err: any) {
      setDecisionError(err.message || 'Error contacting decision service.');
    } finally {
      setDecisionLoading(false);
    }
  };

  const handleFeedbackSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!incident) return;
    setSubmittingFeedback(true);
    try {
      const res = await submitAnalystFeedback(incidentId, {
        verdict,
        analyst_severity_assessment: feedbackSeverity,
        notes,
        analyst_id: 'sec_analyst_soc',
      });
      if (res.success && res.feedback) {
        setFeedback([res.feedback, ...feedback]);
        setNotes('');
        if (verdict === 'FALSE_POSITIVE') {
          setIncident({ ...incident, triage_status: 'FALSE_POSITIVE' });
        }
      }
    } catch (err: any) {
      alert(`Failed to submit feedback: ${err.message}`);
    } finally {
      setSubmittingFeedback(false);
    }
  };

  if (loading) {
    return (
      <div className="container" style={{ maxWidth: '1100px' }}>
        <LoadingSkeleton rows={10} />
      </div>
    );
  }

  if (error || !incident) {
    return (
      <div className="container" style={{ maxWidth: '1100px' }}>
        <Link href="/incidents" className="btn btn-outline" style={{ marginBottom: '1rem' }}>
          ← Back to Incident Queue
        </Link>
        <ErrorBanner message={error || 'Incident not found'} onRetry={loadIncident} />
      </div>
    );
  }

  const sub = incident.sub_scores;
  const recomposedSum = sub
    ? sub.c_ml_contrib + sub.sev_contrib + sub.vol_contrib + sub.rule_contrib
    : 0;

  return (
    <div className="container" style={{ maxWidth: '1100px' }}>
      {/* Back button */}
      <div style={{ marginBottom: '1rem' }}>
        <Link href="/incidents" style={{ color: 'var(--text-muted)', fontSize: '0.875rem' }}>
          ← Back to Incident Queue
        </Link>
      </div>

      {/* Incident Header */}
      <div
        className="card"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '1rem',
          marginBottom: '1.25rem',
        }}
      >
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.35rem' }}>
            <h1 style={{ fontSize: '1.5rem', fontWeight: 800 }}>Incident #{incident.incident_id}</h1>
            {/* Hard Rule 1: Always show severity_tier right next to risk_score */}
            <SeverityBadge tier={incident.severity_tier} />
            <RiskScoreBar score={incident.risk_score} />
          </div>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
            Target: <strong>{incident.destination_ip || 'Internal Host'}</strong>:{incident.destination_port} | Threat: <strong>{incident.primary_threat}</strong>
          </p>
        </div>

        {/* Triage Status Control */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>Triage Status:</span>
          <select
            value={incident.triage_status}
            onChange={(e) => handleStatusChange(e.target.value as TriageStatus)}
            disabled={statusUpdating}
            className="select-field"
            style={{ fontWeight: 600 }}
          >
            <option value="NEW">NEW</option>
            <option value="IN_REVIEW">IN REVIEW</option>
            <option value="MITIGATED">MITIGATED</option>
            <option value="FALSE_POSITIVE">FALSE POSITIVE</option>
          </select>
        </div>
      </div>

      {/* Mandatory Operational Disclosure */}
      <div className="notice-box">
        <strong>Domain Advisory Notice:</strong> The transparent incident risk score balances ML confidence ($w_1=0.30$),
        heuristic threat severity ($w_2=0.10$), log-scaled flow volume ($w_3=0.30$), and deterministic rule bonus ($w_4=0.30$).
        Low-volume critical exploits (Infiltration, SQLi) receive composite scores (~49.4) comparable to port scans (~47.2).
        Review the semantic Severity Tier alongside the score.
      </div>

      {/* Grid: Evidence Panel + Risk Decomposition */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: '1.25rem', marginBottom: '1.25rem' }}>
        {/* Evidence Panel */}
        <div className="card">
          <h2 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.85rem', borderBottom: '1px solid var(--border-color)', paddingBottom: '0.5rem' }}>
            Telemetry Evidence (Schema v1.1)
          </h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', fontSize: '0.875rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Source IP:</span>
              <span style={{ fontFamily: 'monospace' }}>{incident.source_ip || '0.0.0.0'}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Destination IP / Port:</span>
              <span style={{ fontFamily: 'monospace' }}>{incident.destination_ip || '0.0.0.0'}:{incident.destination_port}</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Flow Count:</span>
              <span style={{ fontWeight: 600 }}>{incident.flow_count} flows</span>
            </div>
            {incident.flow_count >= 25 && (
              <div style={{ fontSize: '0.78rem', color: 'var(--accent-amber)', backgroundColor: 'rgba(245, 158, 11, 0.1)', padding: '0.35rem 0.6rem', borderRadius: '4px' }}>
                ℹ️ {incident.flow_count_cap_note || 'Volume saturates at N_ref=25 flows (S_vol=100.00)'}
              </div>
            )}
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Duration:</span>
              <span>{incident.duration_s.toFixed(1)} seconds</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>ML Attack Probability:</span>
              <span>{(incident.mean_p_attack * 100).toFixed(2)}%</span>
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span style={{ color: 'var(--text-muted)' }}>Deterministic Rule Hit:</span>
              <span>
                {incident.has_rule_hit ? (
                  <span className="badge badge-high">R104 PORT BRUTE FORCE</span>
                ) : (
                  <span style={{ color: 'var(--text-dim)' }}>None</span>
                )}
              </span>
            </div>
          </div>
        </div>

        {/* Risk Breakdown Panel */}
        <div className="card">
          <h2 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.85rem', borderBottom: '1px solid var(--border-color)', paddingBottom: '0.5rem' }}>
            Transparent Risk Decomposition
          </h2>
          {sub ? (
            <div>
              {/* Stacked visual bar */}
              <div
                style={{
                  height: '14px',
                  borderRadius: '7px',
                  overflow: 'hidden',
                  display: 'flex',
                  backgroundColor: '#1f293d',
                  marginBottom: '1rem',
                }}
              >
                <div style={{ width: `${sub.c_ml_contrib}%`, backgroundColor: '#3b82f6' }} title={`ML: ${sub.c_ml_contrib}`} />
                <div style={{ width: `${sub.sev_contrib}%`, backgroundColor: '#9b59b6' }} title={`Severity: ${sub.sev_contrib}`} />
                <div style={{ width: `${sub.vol_contrib}%`, backgroundColor: '#10b981' }} title={`Volume: ${sub.vol_contrib}`} />
                <div style={{ width: `${sub.rule_contrib}%`, backgroundColor: '#f59e0b' }} title={`Rule: ${sub.rule_contrib}`} />
              </div>

              {/* Sub-score items */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', fontSize: '0.85rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <span style={{ width: '10px', height: '10px', backgroundColor: '#3b82f6', borderRadius: '2px' }} />
                    ML Confidence ($w_1 = 0.30$):
                  </span>
                  <span style={{ fontWeight: 600 }}>+{sub.c_ml_contrib.toFixed(2)}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <span style={{ width: '10px', height: '10px', backgroundColor: '#9b59b6', borderRadius: '2px' }} />
                    Threat Severity ($w_2 = 0.10$):
                  </span>
                  <span style={{ fontWeight: 600 }}>+{sub.sev_contrib.toFixed(2)}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <span style={{ width: '10px', height: '10px', backgroundColor: '#10b981', borderRadius: '2px' }} />
                    Log Volume ($w_3 = 0.30$):
                  </span>
                  <span style={{ fontWeight: 600 }}>+{sub.vol_contrib.toFixed(2)}</span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                    <span style={{ width: '10px', height: '10px', backgroundColor: '#f59e0b', borderRadius: '2px' }} />
                    Rule Bonus ($w_4 = 0.30$):
                  </span>
                  <span style={{ fontWeight: 600 }}>+{sub.rule_contrib.toFixed(2)}</span>
                </div>

                <div
                  style={{
                    borderTop: '1px solid var(--border-color)',
                    paddingTop: '0.5rem',
                    marginTop: '0.3rem',
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontWeight: 700,
                  }}
                >
                  <span>Composite Risk Score:</span>
                  <span style={{ color: 'var(--accent-blue)', fontSize: '1rem' }}>
                    {recomposedSum.toFixed(2)} / 100.00
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <p style={{ color: 'var(--text-muted)' }}>Sub-scores not available for this record.</p>
          )}
        </div>
      </div>

      {/* SHAP Explanation Section */}
      <div className="card" style={{ marginBottom: '1.25rem' }}>
        <h2 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.5rem' }}>
          Explainable AI (SHAP TreeExplainer Attributions)
        </h2>
        {incident.shap_top_features && incident.shap_top_features.length > 0 ? (
          <table className="data-table">
            <thead>
              <tr>
                <th>Feature Name</th>
                <th>Observed Value</th>
                <th>SHAP Contribution</th>
              </tr>
            </thead>
            <tbody>
              {incident.shap_top_features.map((item, idx) => (
                <tr key={idx}>
                  <td style={{ fontWeight: 500 }}>{item.feature}</td>
                  <td style={{ fontFamily: 'monospace' }}>{item.value}</td>
                  <td style={{ color: item.contribution > 0 ? 'var(--accent-red)' : 'var(--accent-green)' }}>
                    {item.contribution > 0 ? `+${item.contribution.toFixed(4)}` : item.contribution.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p style={{ color: 'var(--text-dim)', fontSize: '0.875rem', fontStyle: 'italic', padding: '0.5rem 0' }}>
            SHAP attribution not attached to this incident record.
          </p>
        )}
      </div>

      {/* Decision Support Panel (Advisory Role) */}
      <div className="card" style={{ marginBottom: '1.25rem', borderColor: '#2563eb' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
          <div>
            <h2 style={{ fontSize: '1.2rem', fontWeight: 800, color: '#93c5fd' }}>
              Decision Support Guidance
            </h2>
            {/* Hard rule 5: Mandatory advisory label */}
            <span style={{ fontSize: '0.78rem', color: '#9ca3af', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
              Decision support — advisory, not a detection result
            </span>
          </div>

          <button
            onClick={handleGenerateDecision}
            disabled={decisionLoading}
            className="btn btn-primary"
            style={{ fontSize: '0.85rem' }}
          >
            {decisionLoading ? 'Generating...' : incident.decision_output ? 'Regenerate Guidance' : 'Generate Guidance'}
          </button>
        </div>

        {decisionError && <ErrorBanner message={decisionError} />}

        {incident.decision_output ? (
          <div style={{ marginTop: '1rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            {/* Guidance Origin Badge */}
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span className="badge badge-high" style={{ backgroundColor: 'rgba(37, 99, 235, 0.2)', color: '#93c5fd' }}>
                Validated Guidance
              </span>
              <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                Confidence: <strong>{incident.decision_output.confidence_and_caveats?.confidence_level || 'HIGH'}</strong>
              </span>
            </div>

            {/* Assessment Summary */}
            <div style={{ backgroundColor: '#0d1322', padding: '0.85rem', borderRadius: '6px' }}>
              <h3 style={{ fontSize: '0.9rem', fontWeight: 700, color: '#e5e7eb', marginBottom: '0.35rem' }}>
                Assessment Summary
              </h3>
              <p style={{ fontSize: '0.875rem', color: '#d1d5db', lineHeight: 1.5 }}>
                {incident.decision_output.assessment_summary?.text}
              </p>
              <div style={{ display: 'flex', gap: '0.35rem', marginTop: '0.5rem', flexWrap: 'wrap' }}>
                {incident.decision_output.assessment_summary?.citations?.map((cit) => (
                  <span key={cit} className="badge badge-zero" style={{ fontSize: '0.65rem' }}>
                    {cit}
                  </span>
                ))}
              </div>
            </div>

            {/* Primary Hypothesis */}
            {incident.decision_output.primary_hypothesis && (
              <div style={{ backgroundColor: '#0d1322', padding: '0.85rem', borderRadius: '6px' }}>
                <h3 style={{ fontSize: '0.9rem', fontWeight: 700, color: '#e5e7eb', marginBottom: '0.35rem' }}>
                  Primary Threat Hypothesis: {incident.decision_output.primary_hypothesis.attack_category}
                </h3>
                <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
                  {incident.decision_output.primary_hypothesis.rationale}
                </p>
              </div>
            )}

            {/* Recommended Actions */}
            {incident.decision_output.recommended_actions && (
              <div>
                <h3 style={{ fontSize: '0.95rem', fontWeight: 700, marginBottom: '0.5rem' }}>
                  Recommended Containment & Investigation Actions
                </h3>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  {incident.decision_output.recommended_actions.map((act, i) => (
                    <div
                      key={act.action_id || i}
                      style={{
                        backgroundColor: '#0d1322',
                        padding: '0.75rem',
                        borderRadius: '6px',
                        borderLeft: `3px solid ${act.priority === 'IMMEDIATE' ? 'var(--accent-red)' : 'var(--accent-blue)'}`,
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
                        <span style={{ fontWeight: 600, fontSize: '0.85rem' }}>{act.action_id}</span>
                        <span className={`badge ${act.priority === 'IMMEDIATE' ? 'badge-critical' : 'badge-low'}`}>
                          {act.priority}
                        </span>
                      </div>
                      <p style={{ fontSize: '0.85rem', color: '#d1d5db' }}>{act.action_text}</p>
                      <div style={{ display: 'flex', gap: '0.35rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                        {act.citations?.map((c) => (
                          <span key={c} className="badge badge-zero" style={{ fontSize: '0.65rem' }}>
                            {c}
                          </span>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <p style={{ color: 'var(--text-dim)', fontSize: '0.875rem', padding: '0.5rem 0' }}>
            No decision guidance has been requested for this incident yet. Click &quot;Generate Guidance&quot; to invoke grounded decision support.
          </p>
        )}
      </div>

      {/* Analyst Feedback Form & History */}
      <div className="card">
        <h2 style={{ fontSize: '1.1rem', fontWeight: 700, marginBottom: '0.85rem' }}>
          Analyst Feedback & Validation
        </h2>
        <form onSubmit={handleFeedbackSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginBottom: '1.5rem' }}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            <div>
              <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>
                Triage Verdict:
              </label>
              <select
                value={verdict}
                onChange={(e) => setVerdict(e.target.value)}
                className="select-field"
                style={{ width: '100%' }}
              >
                <option value="CONFIRMED_ATTACK">Confirmed Attack</option>
                <option value="FALSE_POSITIVE">False Positive</option>
                <option value="INCONCLUSIVE">Inconclusive</option>
                <option value="POLICY_VIOLATION">Policy Violation</option>
              </select>
            </div>
            <div>
              <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>
                Severity Assessment:
              </label>
              <select
                value={feedbackSeverity}
                onChange={(e) => setFeedbackSeverity(e.target.value)}
                className="select-field"
                style={{ width: '100%' }}
              >
                <option value="CRITICAL">Critical</option>
                <option value="HIGH">High</option>
                <option value="MEDIUM">Medium</option>
                <option value="LOW">Low</option>
                <option value="INFO">Info</option>
              </select>
            </div>
          </div>

          <div>
            <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>
              Analyst Investigation Notes:
            </label>
            <textarea
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Record forensic observations, firewall log cross-references, or remediation notes..."
              rows={3}
              className="input-field"
              style={{ width: '100%', resize: 'vertical' }}
            />
          </div>

          <button
            type="submit"
            disabled={submittingFeedback}
            className="btn btn-outline"
            style={{ alignSelf: 'flex-start', fontSize: '0.85rem' }}
          >
            {submittingFeedback ? 'Saving...' : 'Submit Analyst Assessment'}
          </button>
        </form>

        {/* Feedback History */}
        <div>
          <h3 style={{ fontSize: '0.95rem', fontWeight: 600, marginBottom: '0.5rem', color: 'var(--text-muted)' }}>
            Assessment History ({feedback.length})
          </h3>
          {feedback.length === 0 ? (
            <p style={{ color: 'var(--text-dim)', fontSize: '0.85rem' }}>No feedback recorded yet.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {feedback.map((fb, idx) => (
                <div
                  key={fb._id || idx}
                  style={{
                    backgroundColor: '#0d1322',
                    padding: '0.65rem 0.85rem',
                    borderRadius: '6px',
                    border: '1px solid var(--border-color)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.2rem', fontSize: '0.8rem' }}>
                    <span style={{ fontWeight: 600, color: 'var(--accent-blue)' }}>{fb.analyst_id}</span>
                    <span style={{ color: 'var(--text-dim)' }}>
                      {new Date(fb.timestamp).toLocaleString()}
                    </span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.25rem' }}>
                    <span className="badge badge-medium">{fb.verdict.replace('_', ' ')}</span>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                      Severity: {fb.analyst_severity_assessment}
                    </span>
                  </div>
                  {fb.notes && <p style={{ fontSize: '0.85rem', color: '#d1d5db' }}>{fb.notes}</p>}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

