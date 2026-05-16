// PRESSWISE — Risk Score Card Component

import React from 'react';
import { AlertTriangle, TrendingUp, Clock, User } from 'lucide-react';
import type { Patient, RiskLevel } from '../../types';
import { RISK_COLORS, POSTURE_LABELS } from '../../types';
import clsx from 'clsx';

interface Props {
  patient: Patient;
  selected?: boolean;
  onClick?: () => void;
}

const RISK_RING_COLORS: Record<RiskLevel, string> = {
  low: 'stroke-pw-low',
  moderate: 'stroke-pw-moderate',
  high: 'stroke-pw-high',
  critical: 'stroke-pw-critical',
};

const RISK_GLOW: Record<RiskLevel, string> = {
  low: 'shadow-[0_0_20px_rgba(34,197,94,0.2)]',
  moderate: 'shadow-[0_0_20px_rgba(234,179,8,0.2)]',
  high: 'shadow-[0_0_20px_rgba(249,115,22,0.25)]',
  critical: 'shadow-[0_0_24px_rgba(239,68,68,0.35)]',
};

function RiskRing({ score, level }: { score: number; level: RiskLevel }) {
  const r = 28;
  const circumference = 2 * Math.PI * r;
  const dashOffset = circumference * (1 - score);
  const color = RISK_COLORS[level];

  return (
    <div className="relative flex items-center justify-center">
      <svg width={80} height={80} className="-rotate-90">
        {/* Track */}
        <circle
          cx={40} cy={40} r={r}
          fill="none"
          stroke="rgba(255,255,255,0.06)"
          strokeWidth={7}
        />
        {/* Progress */}
        <circle
          cx={40} cy={40} r={r}
          fill="none"
          stroke={color}
          strokeWidth={7}
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 0.8s ease' }}
        />
      </svg>
      {/* Score label */}
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-lg font-display font-bold leading-none" style={{ color }}>
          {(score * 100).toFixed(0)}
        </span>
        <span className="text-[9px] font-mono text-pw-subtle uppercase tracking-widest">risk</span>
      </div>
    </div>
  );
}

export const RiskScoreCard: React.FC<Props> = ({ patient, selected, onClick }) => {
  const isCritical = patient.risk_level === 'critical';
  const isHigh = patient.risk_level === 'high';
  const durationH = Math.floor(patient.posture_duration_minutes / 60);
  const durationM = Math.round(patient.posture_duration_minutes % 60);

  return (
    <button
      onClick={onClick}
      className={clsx(
        'w-full text-left rounded-xl border p-4 transition-all duration-200 cursor-pointer',
        'hover:border-pw-accent/50 hover:bg-pw-surface/80',
        selected
          ? 'border-pw-accent bg-pw-accent/5 ' + RISK_GLOW[patient.risk_level]
          : 'border-pw-border bg-pw-surface/40',
        isCritical && !selected && 'animate-pulse-slow border-pw-critical/50',
      )}
    >
      <div className="flex items-start gap-4">
        {/* Risk ring */}
        <RiskRing score={patient.risk_score} level={patient.risk_level} />

        {/* Patient info */}
        <div className="flex-1 min-w-0 space-y-2">
          <div className="flex items-start justify-between gap-2">
            <div className="min-w-0">
              <p className="font-display font-semibold text-pw-text text-sm truncate">{patient.name}</p>
              <p className="text-xs text-pw-subtle font-mono">{patient.patient_id} · Bed {patient.bed_number}</p>
            </div>
            {(isCritical || isHigh) && (
              <AlertTriangle
                size={16}
                className={isCritical ? 'text-pw-critical shrink-0' : 'text-pw-high shrink-0'}
              />
            )}
          </div>

          <div className="flex flex-wrap gap-2 text-xs">
            {/* Risk badge */}
            <span
              className={clsx(
                'px-2 py-0.5 rounded-full font-mono uppercase font-semibold tracking-wider border',
                patient.risk_level === 'low' && 'text-pw-low border-pw-low/30 bg-pw-low/10',
                patient.risk_level === 'moderate' && 'text-pw-moderate border-pw-moderate/30 bg-pw-moderate/10',
                patient.risk_level === 'high' && 'text-pw-high border-pw-high/30 bg-pw-high/10',
                patient.risk_level === 'critical' && 'text-pw-critical border-pw-critical/30 bg-pw-critical/10',
              )}
            >
              {patient.risk_level}
            </span>
            {/* Posture */}
            <span className="flex items-center gap-1 text-pw-subtle">
              <TrendingUp size={10} />
              {POSTURE_LABELS[patient.posture]}
            </span>
          </div>

          {/* Duration + ward */}
          <div className="flex items-center justify-between text-xs text-pw-subtle">
            <span className="flex items-center gap-1">
              <Clock size={10} />
              {durationH > 0 ? `${durationH}h ${durationM}m` : `${durationM}m`} in position
            </span>
            <span className="flex items-center gap-1">
              <User size={10} />
              {patient.ward}
            </span>
          </div>

          {/* Braden score indicator */}
          <div className="flex items-center gap-2">
            <span className="text-xs text-pw-subtle font-mono">Braden</span>
            <div className="flex-1 h-1.5 bg-pw-muted/30 rounded-full overflow-hidden">
              <div
                className={clsx(
                  'h-full rounded-full transition-all',
                  patient.braden_score >= 18 ? 'bg-pw-low' :
                  patient.braden_score >= 14 ? 'bg-pw-moderate' :
                  patient.braden_score >= 10 ? 'bg-pw-high' : 'bg-pw-critical',
                )}
                style={{ width: `${(patient.braden_score / 23) * 100}%` }}
              />
            </div>
            <span className="text-xs font-mono text-pw-text">{patient.braden_score}</span>
          </div>
        </div>
      </div>
    </button>
  );
};

export default RiskScoreCard;
