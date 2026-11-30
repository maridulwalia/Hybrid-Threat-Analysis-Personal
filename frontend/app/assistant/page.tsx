'use client';

import React, { useState } from 'react';
import { describeActivity } from '../../lib/api';
import { AssistantDescribeResponse } from '../../lib/types';

const MAX_CHARS = 1500;

const EXAMPLE_PARAGRAPHS = [
  {
    title: 'Developer-written example: Repeated SSH Logins',
    text: 'Host 172.16.0.1 initiated 240 failed SSH login attempts against 192.168.10.50 on port 22 over 90 seconds.',
  },
  {
    title: 'Developer-written example: Multi-Port SYN Probes',
    text: 'External host 172.16.0.1 sent sequential TCP SYN packets across 800 closed ports on 192.168.10.50 in 15 seconds.',
  },
  {
    title: 'Developer-written example: Ambiguous Scheduled Activity',
    text: 'Automated deployment script opened 20 SSH connections on port 22 to 192.168.10.50 during the maintenance window.',
  },
];

function getVerdictLabel(verdict: AssistantDescribeResponse['verdict_category']): string {
  switch (verdict) {
    case 'consistent_with_known_pattern':
      return 'Consistent with Known Pattern (Advisory)';
    case 'insufficient_detail':
      return 'Insufficient Detail';
    case 'no_known_pattern_matched':
      return 'No Known Pattern Matched';
  }
}

function getSourceBadge(mode: AssistantDescribeResponse['generation_mode']): string {
  switch (mode) {
    case 'llm':
      return 'LLM (Gemini)';
    case 'keyword_fallback':
      return 'Keyword Fallback';
    case 'template_fallback':
      return 'Template Fallback';
  }
}

export default function AnalystAssistantPage() {
  const [text, setText] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AssistantDescribeResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (!trimmed) {
      setError('Please enter a short activity description before submitting.');
      return;
    }
    if (text.length > MAX_CHARS) {
      setError(`Description exceeds the ${MAX_CHARS}-character limit.`);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await describeActivity(text, 'llm');
      setResult(res);
    } catch (err: any) {
      setError(err.message || 'Failed to analyze description.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container" style={{ maxWidth: '960px', paddingTop: '1.5rem', paddingBottom: '3rem' }}>
      <div style={{ marginBottom: '1.25rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.4rem' }}>
          <h1 style={{ fontSize: '1.55rem', fontWeight: 800, margin: 0 }}>
            Analyst Assistant
          </h1>
          <span
            style={{
              backgroundColor: '#334155',
              color: '#e2e8f0',
              fontSize: '0.75rem',
              fontWeight: 700,
              padding: '0.2rem 0.6rem',
              borderRadius: '999px',
              border: '1px solid #475569',
            }}
          >
            Advisory — not a detection result
          </span>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', margin: 0 }}>
          Describe observed network or host activity in plain text to map observables against MITRE ATT&amp;CK and NIST SP 800-61r3 reference guidance. This tool never creates incidents or alters risk scores.
        </p>
      </div>

      {/* Privacy Notice & Evaluation Honesty Disclosure (Hidden per request) */}
      {/*
      <div
        style={{
          backgroundColor: 'rgba(59, 130, 246, 0.08)',
          border: '1px solid rgba(59, 130, 246, 0.35)',
          borderRadius: '8px',
          padding: '0.75rem 1rem',
          marginBottom: '1.25rem',
          fontSize: '0.84rem',
          color: '#cbd5e1',
          lineHeight: '1.45',
        }}
      >
        <div style={{ marginBottom: '0.4rem' }}>
          <strong>Privacy Notice:</strong> Free-tier Gemini API prompts may be used by Google to improve its services; use a paid API key in production and do not enter confidential, personal, or sensitive operational data. Submitted text is never stored in MongoDB or written to logs.
        </div>
        <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
          <strong>Evaluation Disclosure &amp; Scope:</strong> Preliminary smoke inputs (24 cases) and keyword dictionaries were authored by the same developer (non-independent evaluation). Random-top-3 baseline is 3/15 (20.00%). Pooled non-attack rejection rate was 4/16 (25.00%, 95% Wilson score CI: [10.18%, 49.50%]). The live LLM path was not systematically evaluated for this assistant, and no prompt-injection robustness claims are made for the LLM path.
        </div>
      </div>
      */}

      {/* Example Paragraphs */}
      <div style={{ marginBottom: '1rem' }}>
        <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--text-muted)', marginBottom: '0.45rem' }}>
          Developer-written examples (click to populate):
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
          {EXAMPLE_PARAGRAPHS.map((ex, i) => (
            <button
              key={i}
              type="button"
              onClick={() => {
                setText(ex.text);
                setError(null);
              }}
              style={{
                backgroundColor: '#1e293b',
                color: '#e2e8f0',
                border: '1px solid #334155',
                borderRadius: '6px',
                padding: '0.4rem 0.7rem',
                fontSize: '0.8rem',
                cursor: 'pointer',
              }}
            >
              {ex.title}
            </button>
          ))}
        </div>
      </div>

      {/* Input Form */}
      <form onSubmit={handleSubmit} className="card" style={{ padding: '1.1rem', marginBottom: '1.5rem' }}>
        <label htmlFor="assistant-textarea" style={{ display: 'block', fontWeight: 600, marginBottom: '0.5rem', fontSize: '0.9rem' }}>
          Activity Description
        </label>
        <textarea
          id="assistant-textarea"
          value={text}
          onChange={(e) => setText(e.target.value)}
          maxLength={MAX_CHARS}
          rows={5}
          placeholder="Describe observed IPs, ports, protocols, packet/flow counts, and durations..."
          style={{
            width: '100%',
            padding: '0.75rem',
            borderRadius: '6px',
            border: '1px solid #334155',
            backgroundColor: '#0f172a',
            color: '#f1f5f9',
            fontSize: '0.9rem',
            resize: 'vertical',
            fontFamily: 'inherit',
          }}
        />
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.6rem' }}>
          <span
            style={{
              fontSize: '0.8rem',
              color: text.length >= MAX_CHARS ? '#f59e0b' : 'var(--text-muted)',
            }}
          >
            {text.length} / {MAX_CHARS} characters
          </span>
          <button
            type="submit"
            disabled={loading || text.trim().length === 0}
            style={{
              backgroundColor: loading || text.trim().length === 0 ? '#334155' : '#2563eb',
              color: '#ffffff',
              border: 'none',
              borderRadius: '6px',
              padding: '0.5rem 1.15rem',
              fontWeight: 600,
              fontSize: '0.88rem',
              cursor: loading || text.trim().length === 0 ? 'not-allowed' : 'pointer',
            }}
          >
            {loading ? 'Analyzing...' : 'Analyze Description'}
          </button>
        </div>
      </form>

      {/* Error State */}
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

      {/* Empty State */}
      {!loading && !error && !result && (
        <div className="card" style={{ padding: '1.5rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
          Enter an activity description above or select one of the developer-written examples to view grounded advisory guidance.
        </div>
      )}

      {/* Result Card (Plain-text rendering only) */}
      {result && !loading && (
        <div className="card" style={{ padding: '1.25rem' }}>
          {/* Badges Header */}
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: '0.75rem', marginBottom: '1rem', borderBottom: '1px solid #334155', paddingBottom: '0.85rem' }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.6rem' }}>
              <span
                style={{
                  backgroundColor: '#334155',
                  color: '#f8fafc',
                  padding: '0.3rem 0.7rem',
                  borderRadius: '6px',
                  fontSize: '0.82rem',
                  fontWeight: 700,
                  border: '1px solid #475569',
                }}
              >
                {getVerdictLabel(result.verdict_category)}
              </span>
              <span
                style={{
                  backgroundColor: '#1e293b',
                  color: '#94a3b8',
                  padding: '0.25rem 0.6rem',
                  borderRadius: '6px',
                  fontSize: '0.76rem',
                  border: '1px solid #334155',
                }}
              >
                Advisory — not a detection result
              </span>
            </div>

            <span
              style={{
                backgroundColor: '#1e293b',
                color: '#93c5fd',
                padding: '0.25rem 0.65rem',
                borderRadius: '999px',
                fontSize: '0.76rem',
                fontWeight: 600,
                border: '1px solid #1d4ed8',
              }}
            >
              Source: {getSourceBadge(result.generation_mode)} ({result.model_id})
            </span>
          </div>

          {/* Fixed Caveat */}
          <div
            style={{
              backgroundColor: 'rgba(245, 158, 11, 0.08)',
              border: '1px solid rgba(245, 158, 11, 0.35)',
              borderRadius: '6px',
              padding: '0.75rem 0.9rem',
              marginBottom: '1.25rem',
              fontSize: '0.84rem',
              color: '#fde68a',
            }}
          >
            {result.fixed_caveat}
          </div>

          {/* Candidate Patterns */}
          <div style={{ marginBottom: '1.25rem' }}>
            <h2 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.6rem' }}>Candidate Patterns</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
              {result.candidates.map((cand, idx) => (
                <div
                  key={idx}
                  style={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    padding: '0.75rem',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.3rem' }}>
                    <strong style={{ fontSize: '0.92rem', color: '#f8fafc' }}>{cand.label}</strong>
                    <span style={{ fontSize: '0.75rem', color: '#93c5fd' }}>
                      Citations: {cand.citations.join(', ')}
                    </span>
                  </div>
                  <p style={{ margin: 0, fontSize: '0.85rem', color: '#cbd5e1' }}>{cand.rationale}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Extracted Entities */}
          <div style={{ marginBottom: '1.25rem' }}>
            <h2 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.5rem' }}>Extracted Observables</h2>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
              {Object.entries(result.extracted_entities)
                .filter(([cid]) => cid !== 'USER-TEXT')
                .map(([cid, item]) => (
                  <span
                    key={cid}
                    style={{
                      backgroundColor: '#1e293b',
                      border: '1px solid #334155',
                      borderRadius: '4px',
                      padding: '0.25rem 0.55rem',
                      fontSize: '0.78rem',
                      color: '#e2e8f0',
                    }}
                  >
                    <strong>{cid}</strong> ({item.field}): {String(item.value)}
                  </span>
                ))}
            </div>
          </div>

          {/* Checks to Run Next */}
          <div style={{ marginBottom: '1.25rem' }}>
            <h2 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.5rem' }}>Checks to Run Next</h2>
            <ul style={{ margin: 0, paddingLeft: '1.25rem', fontSize: '0.86rem', color: '#cbd5e1', lineHeight: 1.6 }}>
              {result.checks_to_run_next.map((chk, idx) => (
                <li key={idx}>{chk}</li>
              ))}
            </ul>
          </div>

          {/* Recommended Actions */}
          <div style={{ marginBottom: '1.25rem' }}>
            <h2 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.5rem' }}>Recommended Actions</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {result.recommended_actions.map((act, idx) => (
                <div
                  key={idx}
                  style={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    padding: '0.7rem',
                    fontSize: '0.85rem',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.25rem' }}>
                    <span style={{ fontWeight: 700, color: '#93c5fd' }}>{act.phase}</span>
                    <span style={{ fontSize: '0.75rem', color: '#94a3b8' }}>
                      Knowledge: {act.knowledge_citations.join(', ')}
                    </span>
                  </div>
                  <div style={{ color: '#e2e8f0' }}>{act.action_text}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Retrieved Reference Chunks */}
          <div>
            <h2 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.5rem' }}>Referenced Knowledge Chunks</h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
              {Object.entries(result.knowledge_chunks).map(([kid, ch]) => (
                <div
                  key={kid}
                  style={{
                    backgroundColor: '#0f172a',
                    border: '1px solid #334155',
                    borderRadius: '6px',
                    padding: '0.7rem',
                    fontSize: '0.82rem',
                  }}
                >
                  <div style={{ fontWeight: 700, color: '#cbd5e1', marginBottom: '0.25rem' }}>
                    [{kid}] {ch.technique_id} — {ch.technique_name} ({ch.section_type})
                    {ch.is_generic ? ' [Generic NIST Baseline]' : ''}
                  </div>
                  <div style={{ color: '#94a3b8', whiteSpace: 'pre-wrap' }}>{ch.text}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
