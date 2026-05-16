// PRESSWISE API Service Layer
// ============================

import type { Patient, Alert, SystemHealth, HistoryPoint } from '../types';

const API_BASE = '/api/v1';

async function apiFetch<T>(path: string): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`API error ${res.status}: ${path}`);
  return res.json() as Promise<T>;
}

export const api = {
  getPatients: () => apiFetch<{ patients: Patient[]; count: number }>('/patients'),
  getPatient: (id: string) => apiFetch<Patient>(`/patients/${id}`),
  getHistory: (id: string, n = 30) =>
    apiFetch<{ patient_id: string; frames: HistoryPoint[] }>(`/patients/${id}/history?n_frames=${n}`),
  getAlerts: (patientId?: string) =>
    apiFetch<{ alerts: Alert[]; count: number }>(
      patientId ? `/alerts?patient_id=${patientId}` : '/alerts'
    ),
  acknowledgeAlert: (alertId: string) =>
    fetch(`${API_BASE}/alerts/${alertId}/acknowledge`, { method: 'POST' }).then(r => r.json()),
  getSystemHealth: () => apiFetch<SystemHealth>('/system/health'),
};
