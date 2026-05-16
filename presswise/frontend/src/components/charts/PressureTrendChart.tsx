// PRESSWISE — Pressure Trend Chart Component

import React from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
} from 'recharts';
import type { HistoryPoint } from '../../types';

interface Props {
  data: HistoryPoint[];
  sacrumThreshold?: number;
  className?: string;
}

interface TooltipProps {
  active?: boolean;
  payload?: Array<{ value: number; name: string; color: string }>;
  label?: string | number;
}

function CustomTooltip({ active, payload, label }: TooltipProps) {
  if (!active || !payload?.length) return null;
  return (
    <div className="bg-pw-surface border border-pw-border rounded-lg px-3 py-2 text-xs shadow-xl">
      <p className="text-pw-subtle font-mono mb-1">Frame {label}</p>
      {payload.map((p, i) => (
        <div key={i} className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: p.color }} />
          <span className="text-pw-subtle capitalize">{p.name.replace('_', ' ')}:</span>
          <span className="text-pw-text font-mono font-medium">{p.value.toFixed(1)}</span>
        </div>
      ))}
    </div>
  );
}

export const PressureTrendChart: React.FC<Props> = ({
  data,
  sacrumThreshold = 65,
  className = '',
}) => {
  if (!data || data.length === 0) {
    return (
      <div className={`flex items-center justify-center h-full text-pw-subtle text-sm ${className}`}>
        No history data
      </div>
    );
  }

  return (
    <div className={className}>
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
          <defs>
            <linearGradient id="gradMean" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#38BDF8" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#38BDF8" stopOpacity={0} />
            </linearGradient>
            <linearGradient id="gradMax" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#F97316" stopOpacity={0.25} />
              <stop offset="95%" stopColor="#F97316" stopOpacity={0} />
            </linearGradient>
            <linearGradient id="gradP95" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#EAB308" stopOpacity={0.2} />
              <stop offset="95%" stopColor="#EAB308" stopOpacity={0} />
            </linearGradient>
          </defs>

          <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />

          <XAxis
            dataKey="frame_index"
            tick={{ fontSize: 10, fill: '#64748B', fontFamily: 'JetBrains Mono' }}
            tickLine={false}
            axisLine={{ stroke: 'rgba(255,255,255,0.06)' }}
          />
          <YAxis
            domain={[0, 100]}
            tick={{ fontSize: 10, fill: '#64748B', fontFamily: 'JetBrains Mono' }}
            tickLine={false}
            axisLine={false}
          />

          <Tooltip content={<CustomTooltip />} />
          <Legend
            wrapperStyle={{ fontSize: 11, fontFamily: '"JetBrains Mono", monospace', color: '#94A3B8' }}
          />

          {/* Threshold reference line */}
          <ReferenceLine
            y={sacrumThreshold}
            stroke="rgba(239,68,68,0.5)"
            strokeDasharray="4 3"
            label={{
              value: 'Threshold',
              position: 'insideTopRight',
              fontSize: 9,
              fill: '#EF4444',
              fontFamily: '"JetBrains Mono", monospace',
            }}
          />

          <Area
            type="monotone"
            dataKey="mean_pressure"
            name="mean_pressure"
            stroke="#38BDF8"
            strokeWidth={2}
            fill="url(#gradMean)"
            dot={false}
            activeDot={{ r: 4, strokeWidth: 0 }}
          />
          <Area
            type="monotone"
            dataKey="p95_pressure"
            name="p95_pressure"
            stroke="#EAB308"
            strokeWidth={1.5}
            fill="url(#gradP95)"
            dot={false}
            activeDot={{ r: 3, strokeWidth: 0 }}
          />
          <Area
            type="monotone"
            dataKey="max_pressure"
            name="max_pressure"
            stroke="#F97316"
            strokeWidth={1.5}
            fill="url(#gradMax)"
            dot={false}
            activeDot={{ r: 3, strokeWidth: 0 }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
};

export default PressureTrendChart;
