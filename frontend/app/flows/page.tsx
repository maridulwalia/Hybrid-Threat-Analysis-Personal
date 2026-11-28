'use client';

import React, { useState } from 'react';
import { explainFlowRow, predictFlowRow } from '../../lib/api';
import { FlowExplainResult, FlowPredictionResult } from '../../lib/types';

const MAX_CSV_BYTES = 100 * 1024; // 100 KB client-side limit
const MAX_ROWS = 20;

interface RowResult {
  rowIndex: number;
  prediction: FlowPredictionResult;
  explanation: FlowExplainResult;
}

function parseCsvRows(csvText: string): { headers: string[]; rows: number[][] } {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one data row.');
  }
  const headers = lines[0].split(',').map((h) => h.trim());
  if (headers.length < 76) {
    throw new Error(`Expected at least 76 CICFlowMeter feature columns, got ${headers.length}.`);
  }
  const dataLines = lines.slice(1, 1 + MAX_ROWS);
  const rows = dataLines.map((line, idx) => {
    const parts = line.split(',').map((v) => v.trim());
    if (parts.length !== headers.length) {
      throw new Error(`Row ${idx + 1} has ${parts.length} columns; expected ${headers.length}.`);
    }
    return parts.map((v) => {
      const n = Number(v);
      if (!Number.isFinite(n)) {
        throw new Error(`Non-numeric value '${v}' in row ${idx + 1}.`);
      }
      return n;
    });
  });
  return { headers, rows };
}

export default function CheckFlowRowsPage() {
  const [csvText, setCsvText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<RowResult[]>([]);

  const handleLoadExample = async () => {
    setError(null);
    try {
      const res = await fetch('/sample_flows.csv');
      if (!res.ok) throw new Error('Failed to load sample_flows.csv');
      const txt = await res.text();
      setCsvText(txt);
    } catch (err: any) {
      setError(err.message || 'Could not load example flow CSV.');
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > MAX_CSV_BYTES) {
      setError(`File exceeds client-side limit of ${MAX_CSV_BYTES / 1024} KB.`);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      setCsvText(String(reader.result || ''));
      setError(null);
    };
    reader.readAsText(file);
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setResults([]);
    if (new Blob([csvText]).size > MAX_CSV_BYTES) {
      setError(`Input exceeds client-side limit of ${MAX_CSV_BYTES / 1024} KB.`);
      return;
    }
    setLoading(true);
    try {
      const { headers, rows } = parseCsvRows(csvText);
      const portIdx = headers.findIndex((h) => h.toLowerCase() === 'destination port');
      const featIndices = headers
        .map((h, i) => ({ h, i }))
        .filter(({ h, i }) => i !== portIdx && h.toLowerCase() !== 'label');

      if (featIndices.length !== 76) {
        throw new Error(`Expected 76 feature columns (excluding Destination Port), found ${featIndices.length}.`);
      }

      const out: RowResult[] = [];
      for (let r = 0; r < rows.length; r++) {
        const featDict: Record<string, number> = {};
        for (const { h, i } of featIndices) {
          featDict[h] = rows[r][i];
        }
        const dport = portIdx >= 0 ? Math.round(rows[r][portIdx]) : undefined;
        const [pred, expl] = await Promise.all([
          predictFlowRow(featDict, dport, r + 1),
          explainFlowRow(featDict, dport, r + 1),
        ]);
        out.push({ rowIndex: r + 1, prediction: pred, explanation: expl });
      }
      setResults(out);
    } catch (err: any) {
      setError(err.message || 'Failed to evaluate flow rows.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container" style={{ maxWidth: '1000px', paddingTop: '1.5rem', paddingBottom: '3rem' }}>
      <div style={{ marginBottom: '1.25rem' }}>
        <h1 style={{ fontSize: '1.55rem', fontWeight: 800, marginBottom: '0.4rem' }}>
          Check Flow Rows
        </h1>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', margin: 0 }}>
          Stateless single/mini-batch evaluation of 76 CICFlowMeter features using XGBoost, R104 rule checks, and SHAP top-5 attributions. No incidents are created and no rows are persisted.
        </p>
      </div>

      <form onSubmit={handleRun} className="card" style={{ padding: '1.1rem', marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'center', marginBottom: '0.75rem' }}>
          <button
            type="button"
            onClick={handleLoadExample}
            style={{
              backgroundColor: '#1e293b',
              color: '#e2e8f0',
              border: '1px solid #334155',
              borderRadius: '6px',
              padding: '0.45rem 0.85rem',
              fontSize: '0.82rem',
              cursor: 'pointer',
            }}
          >
            Load Example Flow
          </button>
          <label style={{ fontSize: '0.82rem', color: '#94a3b8', cursor: 'pointer' }}>
            Upload CSV (max 100 KB, 20 rows):{' '}
            <input type="file" accept=".csv,text/csv" onChange={handleFileUpload} />
          </label>
        </div>

        <textarea
          value={csvText}
          onChange={(e) => setCsvText(e.target.value)}
          rows={6}
          placeholder="Paste CSV header (76 CICFlowMeter columns + optional Destination Port) and up to 20 rows..."
          style={{
            width: '100%',
            padding: '0.75rem',
            borderRadius: '6px',
            border: '1px solid #334155',
            backgroundColor: '#0f172a',
            color: '#f1f5f9',
            fontSize: '0.8rem',
            fontFamily: 'monospace',
          }}
        />

        <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '0.75rem' }}>
          <button
            type="submit"
            disabled={loading || csvText.trim().length === 0}
            style={{
              backgroundColor: loading || csvText.trim().length === 0 ? '#334155' : '#2563eb',
              color: '#ffffff',
              border: 'none',
              borderRadius: '6px',
              padding: '0.5rem 1.2rem',
              fontWeight: 600,
              fontSize: '0.88rem',
              cursor: loading || csvText.trim().length === 0 ? 'not-allowed' : 'pointer',
            }}
          >
            {loading ? 'Evaluating...' : 'Run Flow Check'}
          </button>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          style={{
            backgroundColor: 'rgba(239, 68, 68, 0.1)',
            border: '1px solid rgba(239, 68, 68, 0.45)',
            borderRadius: '8px',
            padding: '0.85rem 1rem',
            marginBottom: '1.25rem',
            color: '#fecaca',
            fontSize: '0.88rem',
          }}
        >
          {error}
        </div>
      )}

      {results.map((r) => (
        <div key={r.rowIndex} className="card" style={{ padding: '1rem', marginBottom: '1rem' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
            <strong>Flow Row #{r.rowIndex}</strong>
            <div style={{ display: 'flex', gap: '0.5rem', fontSize: '0.8rem' }}>
              <span style={{ backgroundColor: '#1e293b', padding: '0.2rem 0.55rem', borderRadius: '4px', border: '1px solid #334155' }}>
                Primary: <strong>{r.prediction.predicted_class}</strong> ({(r.prediction.confidence * 100).toFixed(2)}%)
              </span>
              <span style={{ backgroundColor: '#1e293b', padding: '0.2rem 0.55rem', borderRadius: '4px', border: '1px solid #334155' }}>
                Runner-up: <strong>{r.prediction.runner_up_class}</strong> ({(r.prediction.runner_up_confidence * 100).toFixed(2)}%)
              </span>
              <span style={{ backgroundColor: '#1e293b', padding: '0.2rem 0.55rem', borderRadius: '4px', border: '1px solid #334155' }}>
                R104 Flag: <strong>{r.prediction.r104_flag ? 'YES' : 'NO'}</strong>
              </span>
            </div>
          </div>

          <div style={{ fontSize: '0.82rem', color: '#cbd5e1' }}>
            <div style={{ fontWeight: 600, marginBottom: '0.35rem' }}>SHAP Top-5 Supporting Features:</div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
              {r.explanation.shap_top_5.top_positive_contributions.map((c, i) => (
                <span
                  key={i}
                  style={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '4px',
                    padding: '0.25rem 0.5rem',
                  }}
                >
                  {c.feature}: +{c.attribution.toFixed(4)}
                </span>
              ))}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}
