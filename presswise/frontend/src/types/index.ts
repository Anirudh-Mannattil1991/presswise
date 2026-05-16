// PRESSWISE Frontend Types
// ========================

export type RiskLevel = 'low' | 'moderate' | 'high' | 'critical';
export type PostureState = 'supine' | 'lateral_left' | 'lateral_right' | 'semi_recumbent' | 'prone';
export type AlertSeverity = 'info' | 'warning' | 'high' | 'critical';
export type AlertType = 'pressure_zone' | 'risk_score' | 'repositioning_due' | 'posture_drift' | 'sensor_fault';

export interface ZonePressure {
  mean_pressure: number;
  max_pressure: number;
  duration_minutes: number;
  at_risk: boolean;
}

export interface Patient {
  patient_id: string;
  name: string;
  age: number;
  weight_kg: number;
  braden_score: number;
  diagnosis: string;
  ward: string;
  bed_number: string;
  posture: PostureState;
  risk_score: number;
  risk_level: RiskLevel;
  posture_duration_minutes: number;
  last_repositioned: number;
  zone_pressures: Record<string, ZonePressure>;
}

export interface Heatmap {
  rows: number;
  cols: number;
  data: number[];
  min_value: number;
  max_value: number;
}

export interface Alert {
  alert_id: string;
  patient_id: string;
  alert_type: AlertType;
  severity: AlertSeverity;
  zone: string | null;
  message: string;
  recommendations: string[];
  risk_score: number | null;
  pressure_value: number | null;
  acknowledged: boolean;
  created_at: number;
  acknowledged_at: number | null;
}

export interface PressureFrame {
  type: 'pressure_frame';
  timestamp: number;
  patient_id: string;
  patient: Patient;
  heatmap: Heatmap;
  alerts: Alert[];
  alert_count: number;
}

export interface HistoryPoint {
  frame_index: number;
  mean_pressure: number;
  max_pressure: number;
  p95_pressure: number;
}

export interface SystemHealth {
  status: string;
  uptime_seconds: number;
  inference: {
    reconstruction_ms: number;
    risk_prediction_ms: number;
    total_ms: number;
    mode: 'mock' | 'onnx';
  };
  active_patients: number;
  active_alerts: number;
  cpu_percent: number;
  memory_percent: number;
  version: string;
  timestamp: number;
}

export const RISK_COLORS: Record<RiskLevel, string> = {
  low: '#22C55E',
  moderate: '#EAB308',
  high: '#F97316',
  critical: '#EF4444',
};

export const RISK_BG: Record<RiskLevel, string> = {
  low: 'bg-pw-low/10 border-pw-low/30',
  moderate: 'bg-pw-moderate/10 border-pw-moderate/30',
  high: 'bg-pw-high/10 border-pw-high/30',
  critical: 'bg-pw-critical/10 border-pw-critical/30',
};

export const SEVERITY_COLORS: Record<AlertSeverity, string> = {
  info: '#38BDF8',
  warning: '#EAB308',
  high: '#F97316',
  critical: '#EF4444',
};

export const POSTURE_LABELS: Record<PostureState, string> = {
  supine: 'Supine',
  lateral_left: 'Left Lateral',
  lateral_right: 'Right Lateral',
  semi_recumbent: 'Semi-recumbent',
  prone: 'Prone',
};

export const ZONE_LABELS: Record<string, string> = {
  sacrum: 'Sacrum',
  occiput: 'Occiput',
  left_heel: 'Left Heel',
  right_heel: 'Right Heel',
  left_trochanter: 'L. Trochanter',
  right_trochanter: 'R. Trochanter',
  left_shoulder: 'L. Shoulder',
  right_shoulder: 'R. Shoulder',
};
