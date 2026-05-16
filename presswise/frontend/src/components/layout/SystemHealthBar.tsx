// PRESSWISE — System Health Status Bar

import React from 'react';
import { Activity, Cpu, Database, Wifi, WifiOff, Zap } from 'lucide-react';
import type { SystemHealth } from '../../types';
import clsx from 'clsx';

interface Props {
  health: SystemHealth | null;
  connected: boolean;
}

function StatPill({ icon, label, value, warn }: {
  icon: React.ReactNode;
  label: string;
  value: string;
  warn?: boolean;
}) {
  return (
    <div className={clsx(
      'flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs',
      warn ? 'border-pw-high/30 bg-pw-high/5 text-pw-high' : 'border-pw-border bg-pw-surface/50 text-pw-subtle',
    )}>
      <span className="opacity-70">{icon}</span>
      <span className="font-mono text-pw-subtle">{label}</span>
      <span className={clsx('font-mono font-semibold', warn ? 'text-pw-high' : 'text-pw-text')}>
        {value}
      </span>
    </div>
  );
}

export const SystemHealthBar: React.FC<Props> = ({ health, connected }) => {
  return (
    <div className="flex items-center gap-2 flex-wrap">
      {/* Connection indicator */}
      <div className={clsx(
        'flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-mono',
        connected
          ? 'border-pw-low/30 bg-pw-low/5 text-pw-low'
          : 'border-pw-critical/30 bg-pw-critical/5 text-pw-critical',
      )}>
        {connected ? <Wifi size={12} /> : <WifiOff size={12} />}
        <span>{connected ? 'LIVE' : 'OFFLINE'}</span>
      </div>

      {health && (
        <>
          <StatPill
            icon={<Activity size={11} />}
            label="Latency"
            value={`${health.inference.total_ms.toFixed(0)}ms`}
            warn={health.inference.total_ms > 100}
          />
          <StatPill
            icon={<Cpu size={11} />}
            label="CPU"
            value={`${health.cpu_percent.toFixed(0)}%`}
            warn={health.cpu_percent > 80}
          />
          <StatPill
            icon={<Database size={11} />}
            label="MEM"
            value={`${health.memory_percent.toFixed(0)}%`}
            warn={health.memory_percent > 85}
          />
          <StatPill
            icon={<Zap size={11} />}
            label="Mode"
            value={health.inference.mode.toUpperCase()}
          />
          <StatPill
            icon={<Activity size={11} />}
            label="Uptime"
            value={
              health.uptime_seconds > 3600
                ? `${(health.uptime_seconds / 3600).toFixed(1)}h`
                : `${(health.uptime_seconds / 60).toFixed(0)}m`
            }
          />
        </>
      )}
    </div>
  );
};

export default SystemHealthBar;
