import React from 'react';

interface ErrorBannerProps {
  message: string;
  onRetry?: () => void;
}

export function ErrorBanner({ message, onRetry }: ErrorBannerProps) {
  return (
    <div
      style={{
        backgroundColor: 'rgba(239, 68, 68, 0.15)',
        border: '1px solid rgba(239, 68, 68, 0.4)',
        borderRadius: '6px',
        padding: '0.85rem 1.25rem',
        color: '#fca5a5',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center',
        marginBottom: '1rem',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
        <span style={{ fontSize: '1.2rem' }}>⚠️</span>
        <span style={{ fontSize: '0.9rem', fontWeight: 500 }}>{message}</span>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="btn btn-outline"
          style={{ borderColor: 'rgba(239, 68, 68, 0.5)', color: '#fee2e2', padding: '0.3rem 0.6rem', fontSize: '0.8rem' }}
        >
          Retry
        </button>
      )}
    </div>
  );
}

