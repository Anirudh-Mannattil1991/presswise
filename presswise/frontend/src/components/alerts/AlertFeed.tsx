// PRESSWISE — Alert Feed Component

import React, { useState } from 'react';
import { AlertTriangle, CheckCircle, X, ChevronDown, ChevronUp, Bell } from 'lucide-react';
import type { Alert, AlertSeverity } from '../../types';
import { SEVERITY_COLORS } from '../../types';
import { api } from '../../services/api';
import clsx from 'clsx';

interface Props {
  alerts: Alert[];
  onAcknowledge: (alertId: string) => void;
  maxVisible?: number;
}

const SEVERITY_ICONS: Record<AlertSeverity, React.ReactNode> = {
  info: <Bell size={14} className="text-pw-accent" />,
  warning: <AlertTriangle size={14} className="text-pw-moderate" />,
  high: <AlertTriangle size={14} className="text-pw-high" />,
  critical: <AlertTriangle size={14} className="text-pw-critical animate-pulse" />,
};

function timeAgo(timestamp: number): string {
  const secs = Math.floor(Date.now() / 1000 - timestamp);
  if (secs < 60) return `${secs}s ago`;
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`;
  return `${Math.floor(secs / 3600)}h ago`;
}

interface AlertItemProps {
  alert: Alert;
  onAcknowledge: (id: string) => void;
}

function AlertItem({ alert, onAcknowledge }: AlertItemProps) {
  const [expanded, setExpanded] = useState(false);
  const [acknowledging, setAcknowledging] = useState(false);
  const color = SEVERITY_COLORS[alert.severity];

  const handleAcknowledge = async (e: React.MouseEvent) => {
    e.stopPropagation();
    setAcknowledging(true);
    try {
      await api.acknowledgeAlert(alert.alert_id);
      onAcknowledge(alert.alert_id);
    } catch {
      setAcknowledging(false);
    }
  };

  return (
    <div
      className={clsx(
        'rounded-lg border transition-all duration-200 overflow-hidden',
        alert.severity === 'critical' ? 'border-pw-critical/40 bg-pw-critical/5' :
        alert.severity === 'high'     ? 'border-pw-high/35 bg-pw-high/5' :
        alert.severity === 'warning'  ? 'border-pw-moderate/30 bg-pw-moderate/5' :
                                        'border-pw-border bg-pw-surface/30',
      )}
    >
      {/* Header row */}
      <div
        className="flex items-start gap-3 p-3 cursor-pointer hover:bg-white/[0.02] transition-colors"
        onClick={() => setExpanded(e => !e)}
      >
        <div className="pt-0.5 shrink-0">{SEVERITY_ICONS[alert.severity]}</div>

        <div className="flex-1 min-w-0">
          <div className="flex items-start justify-between gap-2">
            <p className="text-sm text-pw-text leading-snug">{alert.message}</p>
            <button
              onClick={handleAcknowledge}
              disabled={acknowledging}
              className={clsx(
                'shrink-0 p-1 rounded-md transition-colors',
                'text-pw-subtle hover:text-pw-text hover:bg-white/10',
                acknowledging && 'opacity-50 cursor-not-allowed',
              )}
              title="Acknowledge"
            >
              {acknowledging ? (
                <div className="w-4 h-4 border border-current border-t-transparent rounded-full animate-spin" />
              ) : (
                <X size={14} />
              )}
            </button>
          </div>
          <div className="flex items-center gap-2 mt-1">
            <span className="text-xs font-mono text-pw-subtle">{alert.patient_id}</span>
            {alert.zone && (
              <span className="text-xs text-pw-subtle">· {alert.zone.replace('_', ' ')}</span>
            )}
            <span className="text-xs text-pw-subtle ml-auto">{timeAgo(alert.created_at)}</span>
            {alert.recommendations.length > 0 && (
              <span className="text-pw-subtle">
                {expanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Expanded recommendations */}
      {expanded && alert.recommendations.length > 0 && (
        <div className="px-4 pb-3 border-t border-white/5">
          <p className="text-xs font-mono text-pw-subtle uppercase tracking-wider mt-2 mb-2">
            Recommendations
          </p>
          <ul className="space-y-1.5">
            {alert.recommendations.map((rec, i) => (
              <li key={i} className="flex items-start gap-2 text-xs text-pw-text/80">
                <CheckCircle size={11} className="mt-0.5 shrink-0 text-pw-accent" />
                {rec}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export const AlertFeed: React.FC<Props> = ({ alerts, onAcknowledge, maxVisible = 10 }) => {
  const critical = alerts.filter(a => a.severity === 'critical');
  const others = alerts.filter(a => a.severity !== 'critical');
  const sorted = [...critical, ...others].slice(0, maxVisible);

  if (alerts.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-10 text-center">
        <CheckCircle size={32} className="text-pw-low mb-3 opacity-70" />
        <p className="text-pw-subtle text-sm">No active alerts</p>
        <p className="text-pw-subtle/60 text-xs mt-1">All patients within safe thresholds</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {sorted.map(alert => (
        <AlertItem key={alert.alert_id} alert={alert} onAcknowledge={onAcknowledge} />
      ))}
      {alerts.length > maxVisible && (
        <p className="text-center text-xs text-pw-subtle py-2">
          +{alerts.length - maxVisible} more alerts
        </p>
      )}
    </div>
  );
};

export default AlertFeed;
