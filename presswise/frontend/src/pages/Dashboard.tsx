// PRESSWISE — Main Clinical Dashboard Page
// ==========================================
// Real-time pressure injury prevention monitoring dashboard.

import React, { useState, useEffect, useCallback } from 'react';
import { Activity, Bell, Users, RefreshCw, LayoutGrid } from 'lucide-react';
import { usePressureStream } from '../hooks/usePressureStream';
import { usePatients } from '../hooks/usePatients';
import { useSystemHealth } from '../hooks/useSystemHealth';
import { api } from '../services/api';
import type { Alert, HistoryPoint } from '../types';

import { RiskScoreCard } from '../components/dashboard/RiskScoreCard';
import { PressureHeatmap } from '../components/dashboard/PressureHeatmap';
import { PressureTrendChart } from '../components/charts/PressureTrendChart';
import { AlertFeed } from '../components/alerts/AlertFeed';
import { ZonePressurePanel } from '../components/dashboard/ZonePressurePanel';
import { PostureIndicator } from '../components/dashboard/PostureIndicator';
import { SystemHealthBar } from '../components/layout/SystemHealthBar';
import clsx from 'clsx';

export default function DashboardPage() {
  const [selectedPatientId, setSelectedPatientId] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [globalAlerts, setGlobalAlerts] = useState<Alert[]>([]);
  const [showZones, setShowZones] = useState(true);

  const { patients, loading: patientsLoading } = usePatients();
  const { health, connected } = useSystemHealth();
  const { frame, status: wsStatus, frameCount } = usePressureStream(selectedPatientId);

  // Select first patient by default
  useEffect(() => {
    if (patients.length > 0 && !selectedPatientId) {
      setSelectedPatientId(patients[0].patient_id);
    }
  }, [patients, selectedPatientId]);

  // Load pressure history when patient changes
  useEffect(() => {
    if (!selectedPatientId) return;
    let cancelled = false;
    const load = async () => {
      try {
        const res = await api.getHistory(selectedPatientId, 40);
        if (!cancelled) setHistory(res.frames);
      } catch { /* ignore */ }
    };
    load();
    const interval = setInterval(load, 4000);
    return () => { cancelled = true; clearInterval(interval); };
  }, [selectedPatientId]);

  // Load global alerts
  useEffect(() => {
    const loadAlerts = async () => {
      try {
        const res = await api.getAlerts();
        setGlobalAlerts(res.alerts);
      } catch { /* ignore */ }
    };
    loadAlerts();
    const interval = setInterval(loadAlerts, 3000);
    return () => clearInterval(interval);
  }, []);

  const handleAcknowledge = useCallback((alertId: string) => {
    setGlobalAlerts(prev => prev.filter(a => a.alert_id !== alertId));
  }, []);

  // Current patient data from WebSocket frame or fallback to patients list
  const selectedPatient =
    frame?.patient_id === selectedPatientId ? frame.patient :
    patients.find(p => p.patient_id === selectedPatientId) ?? null;

  const currentHeatmap = frame?.patient_id === selectedPatientId ? frame.heatmap : null;
  const criticalCount = globalAlerts.filter(a => a.severity === 'critical').length;
  const highRiskCount = patients.filter(p => p.risk_level === 'high' || p.risk_level === 'critical').length;

  return (
    <div className="min-h-screen bg-pw-bg flex flex-col">
      {/* ── Header ── */}
      <header className="border-b border-pw-border bg-pw-surface/60 backdrop-blur-sm sticky top-0 z-50">
        <div className="max-w-[1600px] mx-auto px-6 py-3 flex items-center gap-4">
          {/* Logo */}
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="w-8 h-8 rounded-lg bg-pw-accent/20 border border-pw-accent/40 flex items-center justify-center">
              <Activity size={16} className="text-pw-accent" />
            </div>
            <div>
              <span className="font-display font-bold text-pw-text tracking-tight">PRESS</span>
              <span className="font-display font-bold text-pw-accent tracking-tight">WISE</span>
            </div>
            <span className="hidden sm:block text-xs font-mono text-pw-subtle border border-pw-border rounded px-1.5 py-0.5">
              PROTOTYPE
            </span>
          </div>

          {/* Summary stats */}
          <div className="hidden md:flex items-center gap-6 ml-6 text-sm">
            <div className="flex items-center gap-2">
              <Users size={14} className="text-pw-subtle" />
              <span className="text-pw-subtle font-mono">{patients.length}</span>
              <span className="text-pw-subtle">patients</span>
            </div>
            <div className="flex items-center gap-2">
              <Bell size={14} className={criticalCount > 0 ? 'text-pw-critical' : 'text-pw-subtle'} />
              <span className={clsx('font-mono', criticalCount > 0 ? 'text-pw-critical font-bold' : 'text-pw-subtle')}>
                {criticalCount}
              </span>
              <span className="text-pw-subtle">critical</span>
            </div>
            <div className={clsx('flex items-center gap-2', highRiskCount > 0 ? '' : '')}>
              <LayoutGrid size={14} className={highRiskCount > 0 ? 'text-pw-high' : 'text-pw-subtle'} />
              <span className={clsx('font-mono', highRiskCount > 0 ? 'text-pw-high' : 'text-pw-subtle')}>
                {highRiskCount}
              </span>
              <span className="text-pw-subtle">high risk</span>
            </div>
          </div>

          <div className="flex-1" />

          {/* System health */}
          <SystemHealthBar health={health} connected={connected} />

          {/* Frame counter */}
          {wsStatus === 'connected' && (
            <div className="hidden lg:flex items-center gap-1.5 text-xs font-mono text-pw-subtle">
              <div className="w-1.5 h-1.5 rounded-full bg-pw-low animate-pulse" />
              <span>LIVE · {frameCount} frames</span>
            </div>
          )}
        </div>
      </header>

      {/* ── Main Layout ── */}
      <div className="flex-1 max-w-[1600px] mx-auto w-full px-6 py-6">
        <div className="grid grid-cols-12 gap-5 h-full">

          {/* ─ Left: Patient List ─ */}
          <div className="col-span-12 lg:col-span-3 xl:col-span-2 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">Patients</h2>
              {patientsLoading && <RefreshCw size={12} className="text-pw-subtle animate-spin" />}
            </div>

            <div className="space-y-2">
              {patients.map(p => (
                <RiskScoreCard
                  key={p.patient_id}
                  patient={p}
                  selected={p.patient_id === selectedPatientId}
                  onClick={() => setSelectedPatientId(p.patient_id)}
                />
              ))}
              {patients.length === 0 && !patientsLoading && (
                <div className="text-center py-8 text-pw-subtle text-sm">
                  <p>No patients loaded</p>
                  <p className="text-xs mt-1">Start the backend server</p>
                </div>
              )}
            </div>
          </div>

          {/* ─ Center: Heatmap + Patient Detail ─ */}
          <div className="col-span-12 lg:col-span-6 xl:col-span-7 space-y-5">

            {/* Patient header */}
            {selectedPatient && (
              <div className="flex items-start justify-between gap-4 animate-fade-in">
                <div>
                  <h1 className="text-xl font-display font-bold text-pw-text">
                    {selectedPatient.name}
                  </h1>
                  <p className="text-sm text-pw-subtle font-mono mt-0.5">
                    {selectedPatient.age}y · {selectedPatient.ward} · Bed {selectedPatient.bed_number} ·{' '}
                    <span className="text-pw-text">{selectedPatient.diagnosis}</span>
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    onClick={() => setShowZones(s => !s)}
                    className={clsx(
                      'text-xs font-mono px-3 py-1.5 rounded-lg border transition-colors',
                      showZones
                        ? 'border-pw-accent/40 text-pw-accent bg-pw-accent/10'
                        : 'border-pw-border text-pw-subtle',
                    )}
                  >
                    Zones {showZones ? 'ON' : 'OFF'}
                  </button>
                </div>
              </div>
            )}

            {/* Heatmap + posture + zones row */}
            <div className="grid grid-cols-2 gap-5">
              {/* Heatmap */}
              <div className="col-span-2 sm:col-span-1 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">
                    Pressure Map
                  </h3>
                  <div className={clsx(
                    'flex items-center gap-1.5 text-xs font-mono',
                    wsStatus === 'connected' ? 'text-pw-low' :
                    wsStatus === 'connecting' ? 'text-pw-moderate' : 'text-pw-critical',
                  )}>
                    <div className={clsx(
                      'w-1.5 h-1.5 rounded-full',
                      wsStatus === 'connected' ? 'bg-pw-low animate-pulse' :
                      wsStatus === 'connecting' ? 'bg-pw-moderate' : 'bg-pw-critical',
                    )} />
                    {wsStatus}
                  </div>
                </div>
                <PressureHeatmap
                  heatmap={currentHeatmap}
                  width={320}
                  height={400}
                  showZones={showZones}
                />
              </div>

              {/* Right column: posture + zones */}
              <div className="col-span-2 sm:col-span-1 space-y-5">
                {/* Posture indicator */}
                {selectedPatient && (
                  <div className="bg-pw-surface/40 border border-pw-border rounded-xl p-4 space-y-3">
                    <h3 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">Posture</h3>
                    <PostureIndicator
                      posture={selectedPatient.posture}
                      durationMinutes={selectedPatient.posture_duration_minutes}
                    />
                  </div>
                )}

                {/* Zone pressures */}
                {selectedPatient && (
                  <div className="bg-pw-surface/40 border border-pw-border rounded-xl p-4 space-y-3">
                    <h3 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">
                      Zone Pressures
                    </h3>
                    <ZonePressurePanel patient={selectedPatient} />
                  </div>
                )}
              </div>
            </div>

            {/* Pressure trend */}
            <div className="bg-pw-surface/40 border border-pw-border rounded-xl p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">
                  Pressure History
                </h3>
                <span className="text-xs font-mono text-pw-subtle">{history.length} frames</span>
              </div>
              <PressureTrendChart data={history} className="h-48" />
            </div>
          </div>

          {/* ─ Right: Alerts ─ */}
          <div className="col-span-12 lg:col-span-3 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-mono uppercase tracking-widest text-pw-subtle">
                Active Alerts
              </h2>
              <div className="flex items-center gap-2">
                {criticalCount > 0 && (
                  <span className="text-xs font-mono text-pw-critical font-bold animate-pulse">
                    {criticalCount} CRITICAL
                  </span>
                )}
                <span className="text-xs font-mono text-pw-subtle">{globalAlerts.length} total</span>
              </div>
            </div>

            <div className="bg-pw-surface/40 border border-pw-border rounded-xl p-4">
              <AlertFeed
                alerts={globalAlerts}
                onAcknowledge={handleAcknowledge}
                maxVisible={12}
              />
            </div>

            {/* Disclaimer */}
            <div className="bg-pw-surface/30 border border-pw-border/50 rounded-xl p-3 mt-auto">
              <p className="text-xs text-pw-subtle/60 leading-relaxed">
                ⚠ Research prototype only. Not a medical device. All data is synthetic.
                Clinical decisions must not be based on this system.
              </p>
            </div>
          </div>

        </div>
      </div>
    </div>
  );
}
