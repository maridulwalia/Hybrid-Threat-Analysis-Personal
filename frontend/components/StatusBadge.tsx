import React from 'react';
import { TriageStatus } from '../lib/types';

interface StatusBadgeProps {
  status: TriageStatus | string;
}

export function StatusBadge({ status }: StatusBadgeProps) {
  const s = (status || 'NEW').toUpperCase();
  let className = 'badge-new';

  if (s === 'IN_REVIEW') {
    className = 'badge-in_review';
  } else if (s === 'MITIGATED') {
    className = 'badge-mitigated';
  } else if (s === 'FALSE_POSITIVE') {
    className = 'badge-false_positive';
  }

  return (
    <span className={`badge ${className}`}>
      {s.replace('_', ' ')}
    </span>
  );
}

