import React from 'react';

interface LoadingSkeletonProps {
  rows?: number;
}

export function LoadingSkeleton({ rows = 5 }: LoadingSkeletonProps) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', padding: '1rem' }}>
      {Array.from({ length: rows }).map((_, i) => (
        <div
          key={i}
          style={{
            height: '2rem',
            backgroundColor: '#1f293d',
            borderRadius: '4px',
            opacity: 0.7 - i * 0.1,
            animation: 'pulse 1.5s infinite ease-in-out',
          }}
        />
      ))}
    </div>
  );
}

