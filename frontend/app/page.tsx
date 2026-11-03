'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { getStatsOverview, getIncidents } from '../lib/api';
import { StatsOverviewData, OperationalIncident } from '../lib/types';
import { SeverityBadge } from '../components/SeverityBadge';
import { RiskScoreBar } from '../components/RiskScoreBar';
import { StatusBadge } from '../components/StatusBadge';
import { ErrorBanner } from '../components/ErrorBanner';
import { LoadingSkeleton } from '../components/LoadingSkeleton';

export default function OverviewPage() {
  const [stats, setStats] = useState<StatsOverviewData | null>(null);
  const [topIncidents, setTopIncidents] = useState<OperationalIncident[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadData = () => {
    setLoading(true);
    setError(null);
    Promise.all([
      getStatsOverview(),
      getIncidents({ limit: 10, sort_by: 'risk_score', order: 'desc' }),
    ])
      .then(([statsRes, incRes]) => {
        if (statsRes.success && statsRes.data) {
          setStats(statsRes.data);
        } else {
          setError(statsRes.error || 'Failed to load system metrics.');
        }

        if (incRes.success && incRes.incidents) {
          setTopIncidents(incRes.incidents);
        }
      })
      .catch((err) => {
        setError(err.message || 'Error communicating with backend gateway.');
      })
      .finally(() => {
        setLoading(false);
      });
  };

  useEffect(() => {
    loadData();
  }, []);

  if (loading) {
    return (
      <div className="container">
        <LoadingSkeleton rows={10} />
      </div>
    );
  }

  if (error || !stats) {
    return (
      <div className="container">
        <ErrorBanner message={error || 'Could not load dashboard data'} onRetry={loadData} />
      </div>
    );
  }

  // Find max threat count for bar chart scaling
  const maxThreatCount = Math.max(...(stats.top_primary_threats?.map((t) => t.count) || [1]));
  const maxSeverityCount = Math.max(...Object.values(stats.by_severity_tier || { a: 1 }));

  return (
    <div className="container">
      {/* Title & Batch Context Banner */}
      <div style={{ marginBottom: '1.25rem' }}>
        <h1 style={{ fontSize: '1.6rem', fontWeight: 800, marginBottom: '0.4rem' }}>
          Cyber Threat Decision Support Overview
        </h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Executive dashboard aggregating XGBoost flow detections, deterministic security rules, and calibrated risk prioritization.
        </p>
      </div>

      {/* Mandatory Operational Disclosure per AGENTS.md */}
      <div className="notice-box">
        <strong>Batch Evaluation Scope:</strong> The metrics and incidents displayed represent the <strong>unseen report-half test partition</strong> (1,644 incidents)
        processed retrospectively under sliding-gap sessionization (G = 300s), not a live streaming feed.
        Always review the semantic <strong>Severity Tier</strong> alongside composite <strong>Risk Scores</strong> to avoid mistaking operational score for intrinsic impact.
      </div>

      {/* KPI Cards Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
          gap: '1rem',
          marginBottom: '1.5rem',
        }}
      >
        <div className="card">
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Total Incidents
          </span>
          <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: '#f3f4f6' }}>
            {stats.total_incidents.toLocaleString()}
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
            Report partition (unseen test split)
          </span>
        </div>

        <div className="card">
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            High-Risk Priority (≥ 70)
          </span>
          <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--accent-red)' }}>
            {stats.high_risk_incidents}
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
            FTP/SSH Brute Force with rule hits
          </span>
        </div>

        <div className="card">
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Critical & High Tier
          </span>
          <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--accent-amber)' }}>
            {stats.critical_or_high_tier_incidents}
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
            Infiltration & Patator campaigns
          </span>
        </div>

        <div className="card">
          <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase', fontWeight: 600 }}>
            Mean Risk Score
          </span>
          <div style={{ fontSize: '2rem', fontWeight: 800, marginTop: '0.35rem', color: 'var(--accent-blue)' }}>
            {stats.average_risk_score.toFixed(1)}
          </div>
          <span style={{ fontSize: '0.75rem', color: 'var(--text-dim)' }}>
            Max recorded: {stats.max_risk_score.toFixed(1)} / 100
          </span>
        </div>
      </div>

      {/* Two Distribution Charts Grid */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(400px, 1fr))',
          gap: '1.25rem',
          marginBottom: '1.5rem',
        }}
      >
        {/* Severity Tier Breakdown Chart */}
        <div className="card">
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, marginBottom: '1rem' }}>
            Incidents by Expert Severity Tier
          </h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {Object.entries(stats.by_severity_tier || {}).map(([tier, count]) => {
              const pct = (count / maxSeverityCount) * 100;
              return (
                <div key={tier}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.825rem', marginBottom: '0.25rem' }}>
                    <SeverityBadge tier={tier} />
                    <span style={{ fontWeight: 600 }}>{count.toLocaleString()}</span>
                  </div>
                  <div style={{ height: '8px', backgroundColor: '#1f293d', borderRadius: '4px', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.max(pct, 2)}%`,
                        height: '100%',
                        backgroundColor:
                          tier.includes('Critical') || tier.includes('High')
                            ? 'var(--accent-red)'
                            : tier.includes('Medium')
                            ? 'var(--accent-amber)'
                            : 'var(--accent-blue)',
                        borderRadius: '4px',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Top Threat Classes Chart */}
        <div className="card">
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700, marginBottom: '1rem' }}>
            Top Threat Classes (Plurality Grouping)
          </h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {(stats.top_primary_threats || []).slice(0, 6).map((item) => {
              const pct = (item.count / maxThreatCount) * 100;
              return (
                <div key={item.threat}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.825rem', marginBottom: '0.25rem' }}>
                    <span style={{ fontWeight: 500, color: '#e5e7eb' }}>{item.threat}</span>
                    <span style={{ fontWeight: 600, color: 'var(--text-muted)' }}>{item.count.toLocaleString()}</span>
                  </div>
                  <div style={{ height: '8px', backgroundColor: '#1f293d', borderRadius: '4px', overflow: 'hidden' }}>
                    <div
                      style={{
                        width: `${Math.max(pct, 2)}%`,
                        height: '100%',
                        backgroundColor: item.threat.includes('Patator')
                          ? 'var(--accent-red)'
                          : item.threat.includes('Bot')
                          ? 'var(--accent-amber)'
                          : 'var(--accent-cyan)',
                        borderRadius: '4px',
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Top 10 Priority Incidents Table */}
      <div className="card">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
          <div>
            <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>
              Top Priority Triage Incidents
            </h2>
            <p style={{ fontSize: '0.825rem', color: 'var(--text-muted)' }}>
              Top ranked incidents based on calibrated convex risk score (w1·C_ML + w2·Sev + w3·S_vol + w4·B_rule).
            </p>
          </div>
          <Link href="/incidents" className="btn btn-primary" style={{ fontSize: '0.825rem' }}>
            View Full Queue ({stats.total_incidents.toLocaleString()}) →
          </Link>
        </div>

        <div className="data-table-container">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Threat Class</th>
                <th>Severity Tier & Score</th>
                <th>Volume</th>
                <th>ML Confidence</th>
                <th>Rule Hit</th>
                <th>Triage Status</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {topIncidents.map((inc) => (
                <tr key={inc.incident_id}>
                  <td style={{ fontWeight: 700, color: 'var(--accent-blue)' }}>
                    #{inc.incident_id}
                  </td>
                  <td style={{ fontWeight: 600 }}>
                    {inc.primary_threat}
                  </td>
                  <td>
                    {/* Hard Rule 1: Always show severity_tier right next to risk_score */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                      <SeverityBadge tier={inc.severity_tier} />
                      <RiskScoreBar score={inc.risk_score} />
                    </div>
                  </td>
                  <td>{inc.flow_count} flows</td>
                  <td>{(inc.mean_ml_confidence * 100).toFixed(1)}%</td>
                  <td>
                    {inc.has_rule_hit ? (
                      <span className="badge badge-high" style={{ fontSize: '0.7rem' }}>R104 HIT</span>
                    ) : (
                      <span style={{ color: 'var(--text-dim)', fontSize: '0.8rem' }}>None</span>
                    )}
                  </td>
                  <td>
                    <StatusBadge status={inc.triage_status} />
                  </td>
                  <td>
                    <Link
                      href={`/incidents/${inc.incident_id}`}
                      className="btn btn-outline"
                      style={{ padding: '0.25rem 0.55rem', fontSize: '0.75rem' }}
                    >
                      Investigate
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
