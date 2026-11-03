'use client';

import React, { useEffect, useState } from 'react';
import { getSystemHealth } from '../lib/api';
import { SystemHealthResponse } from '../lib/types';

export function DegradedBanner() {
  const [health, setHealth] = useState<SystemHealthResponse | null>(null);
  const [fetchError, setFetchError] = useState<boolean>(false);

  useEffect(() => {
    let isMounted = true;
    getSystemHealth()
      .then((data) => {
        if (isMounted) {
          setHealth(data);
          setFetchError(false);
        }
      })
      .catch(() => {
        if (isMounted) setFetchError(true);
      });

    return () => {
      isMounted = false;
    };
  }, []);

  if (fetchError) {
    return (
      <div
        style={{
          backgroundColor: 'rgba(239, 68, 68, 0.2)',
          borderBottom: '1px solid rgba(239, 68, 68, 0.4)',
          color: '#fca5a5',
          padding: '0.6rem 1.5rem',
          fontSize: '0.85rem',
          display: 'flex',
          alignItems: 'center',
          gap: '0.6rem',
        }}
      >
        <span>⚠️</span>
        <span>
          <strong>Backend Gateway Unreachable:</strong> Express service on port 4000 is not responding. Start the backend to view live incidents.
        </span>
      </div>
    );
  }

  if (!health) return null;

  const isDegraded = health.status === 'degraded' || (health.mlService && health.mlService.status === 'unreachable');

  if (isDegraded) {
    return (
      <div
        style={{
          backgroundColor: 'rgba(245, 158, 11, 0.15)',
          borderBottom: '1px solid rgba(245, 158, 11, 0.3)',
          color: '#fde68a',
          padding: '0.6rem 1.5rem',
          fontSize: '0.85rem',
          display: 'flex',
          alignItems: 'center',
          gap: '0.6rem',
        }}
      >
        <span>⚠️</span>
        <span>
          <strong>Degraded Mode Active:</strong> ML service is unreachable. Serving cached operational incidents and deterministic scores from MongoDB without interruption.
        </span>
      </div>
    );
  }

  return null;
}

