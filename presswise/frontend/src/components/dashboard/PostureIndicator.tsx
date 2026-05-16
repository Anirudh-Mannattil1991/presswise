// PRESSWISE — Posture State Indicator

import React from 'react';
import type { PostureState } from '../../types';
import { POSTURE_LABELS } from '../../types';
import clsx from 'clsx';

interface Props {
  posture: PostureState;
  durationMinutes: number;
  className?: string;
}

// SVG stick figures for each posture
function PostureFigure({ posture }: { posture: PostureState }) {
  const common = {
    stroke: '#38BDF8',
    strokeWidth: 2.5,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    fill: 'none',
  };

  const figures: Record<PostureState, React.ReactNode> = {
    supine: (
      <svg viewBox="0 0 80 80" className="w-full h-full">
        {/* Bed line */}
        <line x1="8" y1="52" x2="72" y2="52" stroke="#334155" strokeWidth={2} />
        {/* Body */}
        <circle cx="16" cy="44" r="6" {...common} />
        <line x1="22" y1="44" x2="58" y2="44" {...common} />
        <line x1="34" y1="44" x2="30" y2="52" {...common} />
        <line x1="44" y1="44" x2="40" y2="52" {...common} />
        <line x1="58" y1="44" x2="64" y2="52" {...common} strokeOpacity={0.6} />
        <line x1="58" y1="44" x2="70" y2="52" {...common} strokeOpacity={0.6} />
        {/* Pillow */}
        <rect x="8" y="38" width="14" height="8" rx="3" stroke="#475569" strokeWidth={1.5} fill="none" />
      </svg>
    ),
    lateral_left: (
      <svg viewBox="0 0 80 80" className="w-full h-full">
        <line x1="8" y1="60" x2="72" y2="60" stroke="#334155" strokeWidth={2} />
        {/* Head */}
        <circle cx="18" cy="32" r="6" {...common} />
        {/* Body - curved left side down */}
        <path d="M 18 38 Q 22 50 24 60" {...common} />
        {/* Arm */}
        <path d="M 20 42 Q 14 46 12 55" {...common} strokeOpacity={0.7} />
        {/* Leg */}
        <path d="M 22 54 Q 36 58 48 60" {...common} />
        <path d="M 22 56 Q 36 60 50 62" {...common} strokeOpacity={0.5} />
        {/* Pillow */}
        <ellipse cx="18" cy="26" rx="8" ry="4" stroke="#475569" strokeWidth={1.5} fill="none" />
      </svg>
    ),
    lateral_right: (
      <svg viewBox="0 0 80 80" className="w-full h-full">
        <line x1="8" y1="60" x2="72" y2="60" stroke="#334155" strokeWidth={2} />
        <circle cx="62" cy="32" r="6" {...common} />
        <path d="M 62 38 Q 58 50 56 60" {...common} />
        <path d="M 60 42 Q 66 46 68 55" {...common} strokeOpacity={0.7} />
        <path d="M 58 54 Q 44 58 32 60" {...common} />
        <path d="M 58 56 Q 44 60 30 62" {...common} strokeOpacity={0.5} />
        <ellipse cx="62" cy="26" rx="8" ry="4" stroke="#475569" strokeWidth={1.5} fill="none" />
      </svg>
    ),
    semi_recumbent: (
      <svg viewBox="0 0 80 80" className="w-full h-full">
        <line x1="8" y1="58" x2="72" y2="58" stroke="#334155" strokeWidth={2} />
        {/* Angled back rest */}
        <line x1="14" y1="58" x2="32" y2="34" stroke="#334155" strokeWidth={2} />
        {/* Head */}
        <circle cx="30" cy="28" r="6" {...common} />
        {/* Torso along backrest */}
        <line x1="26" y1="34" x2="14" y2="52" {...common} />
        {/* Legs horizontal */}
        <line x1="14" y1="52" x2="60" y2="52" {...common} />
        <line x1="14" y1="54" x2="58" y2="54" {...common} strokeOpacity={0.5} />
        {/* Arms */}
        <line x1="22" y1="40" x2="18" y2="50" {...common} strokeOpacity={0.7} />
      </svg>
    ),
    prone: (
      <svg viewBox="0 0 80 80" className="w-full h-full">
        <line x1="8" y1="52" x2="72" y2="52" stroke="#334155" strokeWidth={2} />
        <circle cx="16" cy="44" r="6" {...common} />
        <line x1="22" y1="44" x2="58" y2="44" {...common} />
        <line x1="34" y1="44" x2="28" y2="52" {...common} />
        <line x1="44" y1="44" x2="38" y2="52" {...common} />
        <line x1="58" y1="44" x2="65" y2="52" {...common} strokeOpacity={0.6} />
        {/* Arms forward for prone */}
        <line x1="28" y1="44" x2="20" y2="36" {...common} strokeOpacity={0.7} />
        <line x1="32" y1="44" x2="24" y2="36" {...common} strokeOpacity={0.5} />
      </svg>
    ),
  };

  return figures[posture] || figures.supine;
}

function formatDuration(minutes: number): string {
  if (minutes < 60) return `${Math.round(minutes)}m`;
  const h = Math.floor(minutes / 60);
  const m = Math.round(minutes % 60);
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function durationRiskColor(minutes: number): string {
  if (minutes >= 120) return 'text-pw-critical';
  if (minutes >= 90) return 'text-pw-high';
  if (minutes >= 60) return 'text-pw-moderate';
  return 'text-pw-low';
}

export const PostureIndicator: React.FC<Props> = ({ posture, durationMinutes, className }) => {
  const durationPct = Math.min((durationMinutes / 120) * 100, 100);

  return (
    <div className={clsx('space-y-3', className)}>
      {/* Figure */}
      <div className="flex items-center gap-4">
        <div className="w-20 h-20 shrink-0">
          <PostureFigure posture={posture} />
        </div>
        <div className="space-y-1">
          <p className="font-display font-semibold text-pw-text">{POSTURE_LABELS[posture]}</p>
          <p className="text-xs text-pw-subtle font-mono">Current position</p>
          <div className={clsx('text-lg font-mono font-bold', durationRiskColor(durationMinutes))}>
            {formatDuration(durationMinutes)}
          </div>
          <p className="text-xs text-pw-subtle">in this position</p>
        </div>
      </div>

      {/* Duration bar */}
      <div className="space-y-1">
        <div className="flex justify-between text-xs font-mono text-pw-subtle">
          <span>0</span>
          <span>1h</span>
          <span>2h (threshold)</span>
        </div>
        <div className="h-2 bg-pw-muted/20 rounded-full overflow-hidden">
          <div
            className={clsx(
              'h-full rounded-full transition-all duration-1000',
              durationPct >= 100 ? 'bg-pw-critical' :
              durationPct >= 75 ? 'bg-pw-high' :
              durationPct >= 50 ? 'bg-pw-moderate' : 'bg-pw-low',
            )}
            style={{ width: `${durationPct}%` }}
          />
        </div>
      </div>
    </div>
  );
};

export default PostureIndicator;
