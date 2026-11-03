'use client';

import React, { useEffect, useState, useTransition, Suspense } from 'react';
import { useRouter, useSearchParams, usePathname } from 'next/navigation';
import { getIncidents, IncidentFilterParams } from '../../lib/api';
import { OperationalIncident } from '../../lib/types';
import { SeverityBadge } from '../../components/SeverityBadge';
import { RiskScoreBar } from '../../components/RiskScoreBar';
import { StatusBadge } from '../../components/StatusBadge';
import { ErrorBanner } from '../../components/ErrorBanner';
import { LoadingSkeleton } from '../../components/LoadingSkeleton';

function IncidentsContent() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();

  const [incidents, setIncidents] = useState<OperationalIncident[]>([]);
  const [total, setTotal] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isPending, startTransition] = useTransition();

  // Read state from URL
  const page = parseInt(searchParams.get('page') || '1', 10);
  const severityTier = searchParams.get('severity_tier') || '';
  const primaryThreat = searchParams.get('primary_threat') || '';
  const status = searchParams.get('status') || '';
  const minConfidence = searchParams.get('min_confidence') || '';
  const search = searchParams.get('search') || '';
  const sortBy = searchParams.get('sort_by') || 'risk_score';
  const order = (searchParams.get('order') as 'asc' | 'desc') || 'desc';

  // Local inputs for search
  const [searchInput, setSearchInput] = useState(search);

  const fetchIncidents = () => {
    setLoading(true);
    setError(null);
    const params: IncidentFilterParams = {
      page,
      limit: 20,
      severity_tier: severityTier || undefined,
      primary_threat: primaryThreat || undefined,
      status: status || undefined,
      min_confidence: minConfidence ? parseFloat(minConfidence) : undefined,
      search: search || undefined,
      sort_by: sortBy,
      order,
    };

    getIncidents(params)
      .then((data) => {
        if (data.success) {
          setIncidents(data.incidents || []);
          setTotal(data.total || 0);
          setTotalPages(data.total_pages || 1);
        } else {
          setError(data.error || 'Failed to load incidents.');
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
    fetchIncidents();
  }, [page, severityTier, primaryThreat, status, minConfidence, search, sortBy, order]);

  const updateParam = (key: string, value: string) => {
    const params = new URLSearchParams(searchParams.toString());
    if (value) {
      params.set(key, value);
    } else {
      params.delete(key);
    }
    if (key !== 'page') {
      params.set('page', '1'); // reset page on filter change
    }
    startTransition(() => {
      router.push(`${pathname}?${params.toString()}`);
    });
  };

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    updateParam('search', searchInput.trim());
  };

  return (
    <div className="container">
      {/* Page Title & Operational Metric Disclosure */}
      <div style={{ marginBottom: '1.25rem' }}>
        <h1 style={{ fontSize: '1.6rem', fontWeight: 700, marginBottom: '0.4rem' }}>
          Operational Incident Triage Queue
        </h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Live feed of {total.toLocaleString()} correlated multi-flow security incidents scored via calibrated convex optimization.
        </p>
      </div>

      {/* Mandatory Operational Notice per AGENTS.md */}
      <div className="notice-box">
        <strong>Domain Advisory Notice:</strong> The composite Incident Risk Score is an operational prioritization score,
        not an intrinsic impact ranking. Low-volume critical exploits (Infiltration, SQLi, Heartbleed) score ~44–49,
        comparable to reconnaissance scans (~47). <em>Always evaluate the semantic Severity Tier alongside the composite score.</em>
      </div>

      {/* Filter Toolbar */}
      <div
        className="card"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '1rem',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: '1.25rem',
          padding: '1rem',
        }}
      >
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center' }}>
          {/* IP Search */}
          <form onSubmit={handleSearchSubmit} style={{ display: 'flex', gap: '0.4rem' }}>
            <input
              type="text"
              placeholder="Search IP address..."
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              className="input-field"
              style={{ width: '180px' }}
            />
            <button type="submit" className="btn btn-outline" style={{ padding: '0.45rem 0.75rem' }}>
              Search
            </button>
          </form>

          {/* Severity Tier Filter */}
          <select
            value={severityTier}
            onChange={(e) => updateParam('severity_tier', e.target.value)}
            className="select-field"
          >
            <option value="">All Severity Tiers</option>
            <option value="Critical">Critical</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low / Volumetric Availability">Low / Volumetric</option>
            <option value="Reconnaissance">Reconnaissance</option>
            <option value="Zero">Zero</option>
          </select>

          {/* ML Confidence Filter */}
          <select
            value={minConfidence}
            onChange={(e) => updateParam('min_confidence', e.target.value)}
            className="select-field"
          >
            <option value="">All ML Confidences</option>
            <option value="0.99">≥ 99% ML Confidence</option>
            <option value="0.95">≥ 95% ML Confidence</option>
            <option value="0.90">≥ 90% ML Confidence</option>
            <option value="0.75">≥ 75% ML Confidence</option>
          </select>

          {/* Status Filter */}
          <select
            value={status}
            onChange={(e) => updateParam('status', e.target.value)}
            className="select-field"
          >
            <option value="">All Statuses</option>
            <option value="NEW">New</option>
            <option value="IN_REVIEW">In Review</option>
            <option value="MITIGATED">Mitigated</option>
            <option value="FALSE_POSITIVE">False Positive</option>
          </select>

          {/* Sort By */}
          <select
            value={`${sortBy}_${order}`}
            onChange={(e) => {
              const [sb, ord] = e.target.value.split('_');
              const params = new URLSearchParams(searchParams.toString());
              params.set('sort_by', sb);
              params.set('order', ord);
              params.set('page', '1');
              router.push(`${pathname}?${params.toString()}`);
            }}
            className="select-field"
          >
            <option value="risk_score_desc">Highest Risk First</option>
            <option value="risk_score_asc">Lowest Risk First</option>
            <option value="flow_count_desc">Highest Volume First</option>
            <option value="start_time_desc">Most Recent First</option>
          </select>
        </div>

        {/* Total count badge */}
        <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
          Showing <strong>{incidents.length}</strong> of <strong>{total.toLocaleString()}</strong> incidents
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={fetchIncidents} />}

      {/* Main Table */}
      <div className="data-table-container">
        {loading ? (
          <LoadingSkeleton rows={8} />
        ) : incidents.length === 0 ? (
          <div style={{ padding: '3rem', textAlign: 'center', color: 'var(--text-muted)' }}>
            No incidents matched your filter criteria.
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Source IP</th>
                <th>Dst Port</th>
                <th>Threat Classification</th>
                <th>Severity Tier & Risk Score</th>
                <th>Volume</th>
                <th>ML Conf</th>
                <th>Rule Hit</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {incidents.map((inc) => (
                <tr
                  key={inc.incident_id}
                  onClick={() => router.push(`/incidents/${inc.incident_id}`)}
                >
                  <td style={{ fontWeight: 700, color: 'var(--accent-blue)' }}>
                    #{inc.incident_id}
                  </td>
                  <td style={{ fontFamily: 'monospace', fontSize: '0.85rem' }}>
                    {inc.source_ip || '0.0.0.0'}
                  </td>
                  <td style={{ fontFamily: 'monospace' }}>
                    {inc.destination_port}
                  </td>
                  <td style={{ fontWeight: 600 }}>
                    {inc.primary_threat}
                  </td>
                  <td>
                    {/* Hard Rule 1: Always show severity_tier right next to risk_score */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                      <SeverityBadge tier={inc.severity_tier} />
                      <RiskScoreBar score={inc.risk_score} />
                    </div>
                  </td>
                  <td style={{ color: inc.flow_count >= 25 ? 'var(--accent-amber)' : 'inherit' }}>
                    {inc.flow_count} flows
                  </td>
                  <td>
                    {(inc.mean_ml_confidence * 100).toFixed(1)}%
                  </td>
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
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      {/* Pagination Footer */}
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          marginTop: '1.25rem',
        }}
      >
        <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>
          Page {page} of {totalPages}
        </span>
        <div style={{ display: 'flex', gap: '0.5rem' }}>
          <button
            onClick={() => updateParam('page', (page - 1).toString())}
            disabled={page <= 1 || loading}
            className="btn btn-outline"
            style={{ opacity: page <= 1 ? 0.5 : 1 }}
          >
            Previous
          </button>
          <button
            onClick={() => updateParam('page', (page + 1).toString())}
            disabled={page >= totalPages || loading}
            className="btn btn-outline"
            style={{ opacity: page >= totalPages ? 0.5 : 1 }}
          >
            Next
          </button>
        </div>
      </div>
    </div>
  );
}

export default function IncidentsPage() {
  return (
    <Suspense fallback={<div className="container"><LoadingSkeleton rows={8} /></div>}>
      <IncidentsContent />
    </Suspense>
  );
}

