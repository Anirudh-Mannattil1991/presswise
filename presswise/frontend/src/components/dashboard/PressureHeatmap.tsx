// PRESSWISE — Pressure Heatmap Canvas Component
// ================================================
// Renders the 128×128 pressure map as a colour-mapped canvas
// with anatomical zone overlays.

import React, { useEffect, useRef, useMemo } from 'react';
import type { Heatmap } from '../../types';

interface Props {
  heatmap: Heatmap | null;
  width?: number;
  height?: number;
  showZones?: boolean;
  className?: string;
}

// Thermal colour map: 0=deep blue → 50=green → 75=yellow → 100=red
function pressureToRgb(value: number): [number, number, number] {
  const v = Math.max(0, Math.min(100, value));
  // 5-stop gradient
  const stops: Array<[number, [number, number, number]]> = [
    [0,   [10,  25,  80]],   // deep navy
    [25,  [20,  120, 200]],  // blue
    [45,  [50,  200, 150]],  // teal-green
    [65,  [240, 200, 50]],   // amber
    [80,  [240, 100, 20]],   // orange
    [100, [220, 30,  30]],   // red
  ];

  let lo = stops[0], hi = stops[stops.length - 1];
  for (let i = 0; i < stops.length - 1; i++) {
    if (v >= stops[i][0] && v <= stops[i + 1][0]) {
      lo = stops[i];
      hi = stops[i + 1];
      break;
    }
  }

  const t = (hi[0] - lo[0]) === 0 ? 0 : (v - lo[0]) / (hi[0] - lo[0]);
  return [
    Math.round(lo[1][0] + t * (hi[1][0] - lo[1][0])),
    Math.round(lo[1][1] + t * (hi[1][1] - lo[1][1])),
    Math.round(lo[1][2] + t * (hi[1][2] - lo[1][2])),
  ];
}

// Anatomical zone overlays (as fraction of 128×128)
const ZONE_OVERLAYS = [
  { key: 'sacrum',          label: 'SACRUM',  y: 0.547, x: 0.391, w: 0.219, h: 0.156, color: 'rgba(239,68,68,0.25)' },
  { key: 'occiput',         label: 'HEAD',    y: 0.078, x: 0.391, w: 0.219, h: 0.117, color: 'rgba(59,130,246,0.20)' },
  { key: 'left_heel',       label: 'L. HEEL', y: 0.742, x: 0.156, w: 0.141, h: 0.156, color: 'rgba(234,179,8,0.22)'  },
  { key: 'right_heel',      label: 'R. HEEL', y: 0.742, x: 0.703, w: 0.141, h: 0.156, color: 'rgba(234,179,8,0.22)'  },
  { key: 'left_shoulder',   label: 'L. SHLDR',y: 0.219, x: 0.219, w: 0.156, h: 0.156, color: 'rgba(168,85,247,0.18)' },
  { key: 'right_shoulder',  label: 'R. SHLDR',y: 0.219, x: 0.625, w: 0.156, h: 0.156, color: 'rgba(168,85,247,0.18)' },
];

export const PressureHeatmap: React.FC<Props> = ({
  heatmap,
  width = 320,
  height = 400,
  showZones = true,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);

  // Render heatmap data to canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !heatmap || heatmap.data.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { rows, cols, data } = heatmap;
    const imageData = ctx.createImageData(cols, rows);
    const pixels = imageData.data;

    for (let i = 0; i < rows * cols; i++) {
      const [r, g, b] = pressureToRgb(data[i]);
      pixels[i * 4 + 0] = r;
      pixels[i * 4 + 1] = g;
      pixels[i * 4 + 2] = b;
      pixels[i * 4 + 3] = 220;
    }

    // Draw to offscreen, then scale to display canvas
    const offscreen = new OffscreenCanvas(cols, rows);
    const offCtx = offscreen.getContext('2d')!;
    offCtx.putImageData(imageData, 0, 0);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
  }, [heatmap]);

  // Render zone overlays
  useEffect(() => {
    const canvas = overlayRef.current;
    if (!canvas || !showZones) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const zone of ZONE_OVERLAYS) {
      const x = zone.x * canvas.width;
      const y = zone.y * canvas.height;
      const w = zone.w * canvas.width;
      const h = zone.h * canvas.height;

      ctx.fillStyle = zone.color;
      ctx.fillRect(x, y, w, h);

      ctx.strokeStyle = zone.color.replace('0.2', '0.7').replace('0.25', '0.7').replace('0.22', '0.7').replace('0.18', '0.7');
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x, y, w, h);

      // Label
      ctx.fillStyle = 'rgba(255,255,255,0.85)';
      ctx.font = `bold ${Math.round(canvas.width * 0.032)}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.fillText(zone.label, x + w / 2, y + h / 2 + 4);
    }
  }, [showZones, width, height]);

  // Gradient legend
  const legendGradient = useMemo(() => {
    const stops = [0, 25, 45, 65, 80, 100].map(v => {
      const [r, g, b] = pressureToRgb(v);
      return `rgb(${r},${g},${b})`;
    });
    return `linear-gradient(to right, ${stops.join(', ')})`;
  }, []);

  if (!heatmap) {
    return (
      <div
        className={`flex items-center justify-center bg-pw-surface/50 rounded-xl border border-pw-border ${className}`}
        style={{ width, height }}
      >
        <div className="text-center space-y-3">
          <div className="w-8 h-8 border-2 border-pw-accent border-t-transparent rounded-full animate-spin mx-auto" />
          <p className="text-pw-subtle text-sm font-mono">Acquiring sensor data...</p>
        </div>
      </div>
    );
  }

  return (
    <div className={`flex flex-col gap-3 ${className}`}>
      {/* Canvas stack */}
      <div
        className="relative rounded-xl overflow-hidden border border-pw-border shadow-2xl"
        style={{ width, height }}
      >
        {/* Heatmap layer */}
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          className="absolute inset-0 w-full h-full"
        />
        {/* Zone overlay layer */}
        {showZones && (
          <canvas
            ref={overlayRef}
            width={width}
            height={height}
            className="absolute inset-0 w-full h-full"
          />
        )}
        {/* Subtle vignette */}
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background: 'radial-gradient(ellipse at center, transparent 60%, rgba(11,15,26,0.5) 100%)',
          }}
        />
        {/* Max pressure badge */}
        <div className="absolute top-3 right-3 bg-black/60 backdrop-blur-sm rounded-lg px-2.5 py-1.5 border border-white/10">
          <span className="text-xs font-mono text-pw-subtle">MAX</span>
          <span className="text-sm font-mono text-pw-text ml-1.5">
            {heatmap.max_value.toFixed(1)}
          </span>
        </div>
      </div>

      {/* Colour legend */}
      <div className="flex items-center gap-2">
        <span className="text-xs font-mono text-pw-subtle shrink-0">0</span>
        <div className="flex-1 h-2 rounded-full" style={{ background: legendGradient }} />
        <span className="text-xs font-mono text-pw-subtle shrink-0">100</span>
        <span className="text-xs text-pw-subtle ml-1">units</span>
      </div>
    </div>
  );
};

export default PressureHeatmap;
