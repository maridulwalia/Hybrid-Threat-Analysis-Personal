'use client';

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { getSystemHealth } from '../lib/api';
import { SystemHealthResponse } from '../lib/types';

export function AppHeader() {
  const pathname = usePathname();
  const [health, setHealth] = useState<SystemHealthResponse | null>(null);
  const [isOffline, setIsOffline] = useState(false);

  useEffect(() => {
    let active = true;
    const check = () => {
      getSystemHealth()
        .then((h) => {
          if (active) {
            setHealth(h);
            setIsOffline(false);
          }
        })
        .catch(() => {
          if (active) setIsOffline(true);
        });
    };
    check();
    const interval = setInterval(check, 15000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  let statusColor = '#10b981'; // Green
  let statusText = 'Operational';

  if (isOffline) {
    statusColor = '#ef4444'; // Red
    statusText = 'Gateway Offline';
  } else if (health && (health.status === 'degraded' || health.mlService?.status === 'unreachable')) {
    statusColor = '#f59e0b'; // Amber
    statusText = 'ML Degraded';
  }

  return (
    <header className="app-header">
      <div style={{ display: 'flex', alignItems: 'center', gap: '1.25rem' }}>
        <Link href="/" style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          <div
            style={{
              width: '28px',
              height: '28px',
              borderRadius: '6px',
              backgroundColor: '#3b82f6',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontWeight: 800,
              fontSize: '0.85rem',
              color: 'white',
            }}
          >
            HT
          </div>
          <span style={{ fontWeight: 700, fontSize: '1rem', letterSpacing: '0.02em', color: '#f3f4f6' }}>
            Hybrid Cyber Defence System
          </span>
        </Link>

        <nav className="nav-links">
          <Link
            href="/"
            className={`nav-link ${pathname === '/' ? 'active' : ''}`}
          >
            Overview
          </Link>
          <Link
            href="/incidents"
            className={`nav-link ${pathname.startsWith('/incidents') ? 'active' : ''}`}
          >
            Incident Queue
          </Link>
          <Link
            href="/assistant"
            className={`nav-link ${pathname.startsWith('/assistant') ? 'active' : ''}`}
          >
            Analyst Assistant
          </Link>
          <Link
            href="/flows"
            className={`nav-link ${pathname.startsWith('/flows') ? 'active' : ''}`}
          >
            Check Flow Rows
          </Link>
        </nav>
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', fontSize: '0.8rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
          <span
            style={{
              width: '8px',
              height: '8px',
              borderRadius: '50%',
              backgroundColor: statusColor,
              display: 'inline-block',
            }}
          />
          <span style={{ color: '#9ca3af', fontWeight: 500 }}>{statusText}</span>
        </div>
        <span style={{ color: '#374151' }}>|</span>
        <span style={{ color: '#6b7280', fontSize: '0.75rem' }}>Schema v1.1</span>
      </div>
    </header>
  );
}

