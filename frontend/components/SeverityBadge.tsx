import React from 'react';

interface SeverityBadgeProps {
  tier: string;
}

export function SeverityBadge({ tier }: SeverityBadgeProps) {
  let badgeClass = 'badge-zero';
  const t = tier ? tier.toLowerCase() : '';

  if (t.includes('critical')) {
    badgeClass = 'badge-critical';
  } else if (t.includes('high')) {
    badgeClass = 'badge-high';
  } else if (t.includes('medium')) {
    badgeClass = 'badge-medium';
  } else if (t.includes('low') || t.includes('volumetric')) {
    badgeClass = 'badge-low';
  } else if (t.includes('recon')) {
    badgeClass = 'badge-recon';
  }

  return <span className={`badge ${badgeClass}`}>{tier || 'UNKNOWN'}</span>;
}

