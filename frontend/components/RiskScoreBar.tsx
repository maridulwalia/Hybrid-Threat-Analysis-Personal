import React from 'react';

interface RiskScoreBarProps {
  score: number;
  showBar?: boolean;
}

export function RiskScoreBar({ score, showBar = true }: RiskScoreBarProps) {
  const boundedScore = Math.max(0, Math.min(100, Math.round(score * 10) / 10));

  let color = '#3b82f6'; // blue
  if (boundedScore >= 75) {
    color = '#ef4444'; // red
  } else if (boundedScore >= 55) {
    color = '#f59e0b'; // amber
  } else if (boundedScore >= 35) {
    color = '#06b6d4'; // cyan
  }

  return (
    <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.5rem' }}>
      <span style={{ fontWeight: 700, fontSize: '0.95rem', minWidth: '2.5rem', color }}>
        {boundedScore.toFixed(1)}
      </span>
      {showBar && (
        <div
          style={{
            width: '60px',
            height: '6px',
            backgroundColor: '#1f293d',
            borderRadius: '3px',
            overflow: 'hidden',
          }}
          title={`Risk Score: ${boundedScore}/100`}
        >
          <div
            style={{
              width: `${boundedScore}%`,
              height: '100%',
              backgroundColor: color,
              transition: 'width 0.3s ease',
            }}
          />
        </div>
      )}
    </div>
  );
}

