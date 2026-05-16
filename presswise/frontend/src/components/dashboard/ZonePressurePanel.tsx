// PRESSWISE — Zone Pressure Panel

import React from 'react';
import type { Patient } from '../../types';
import { ZONE_LABELS } from '../../types';
import clsx from 'clsx';

interface Props {
  patient: Patient;
}

function ZoneBar({ label, value, maxValue = 100, atRisk }: {
  label: string;
  value: number;
  maxValue?: number;
  atRisk: boolean;
}) {
  const pct = Math.min((value / maxValue) * 100, 100);
  const color = atRisk
    ? 'bg-pw-critical'
    : value > 50 ? 'bg-pw-high'
    : value > 30 ? 'bg-pw-moderate'
    : 'bg-pw-low';

  return (
    <div className="flex items-center gap-3">
      <span className="text-xs font-mono text-pw-subtle w-24 shrink-0">{label}</span>
      <div className="flex-1 h-2 bg-pw-muted/20 rounded-full overflow-hidden">
        <div
          className={clsx('h-full rounded-full transition-all duration-500', color)}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className={clsx(
        'text-xs font-mono w-10 text-right shrink-0',
        atRisk ? 'text-pw-critical font-bold' : 'text-pw-text',
      )}>
        {value.toFixed(0)}
      </span>
      {atRisk && (
        <span className="text-xs text-pw-critical font-mono shrink-0">⚠</span>
      )}
    </div>
  );
}

export const ZonePressurePanel: React.FC<Props> = ({ patient }) => {
  const zones = Object.entries(patient.zone_pressures);
  if (zones.length === 0) {
    return <p className="text-sm text-pw-subtle text-center py-4">No zone data</p>;
  }

  const atRiskZones = zones.filter(([, z]) => z.at_risk);

  return (
    <div className="space-y-3">
      {atRiskZones.length > 0 && (
        <div className="px-3 py-2 bg-pw-critical/10 border border-pw-critical/30 rounded-lg">
          <p className="text-xs font-mono text-pw-critical font-semibold">
            {atRiskZones.length} zone{atRiskZones.length > 1 ? 's' : ''} at risk:
          </p>
          <p className="text-xs text-pw-critical/80 mt-0.5">
            {atRiskZones.map(([k]) => ZONE_LABELS[k] || k).join(', ')}
          </p>
        </div>
      )}

      <div className="space-y-2">
        {zones.map(([zoneName, zone]) => (
          <ZoneBar
            key={zoneName}
            label={ZONE_LABELS[zoneName] || zoneName}
            value={zone.mean_pressure}
            atRisk={zone.at_risk}
          />
        ))}
      </div>
    </div>
  );
};

export default ZonePressurePanel;
