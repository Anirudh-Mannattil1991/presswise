// PRESSWISE WebSocket Hook
// =========================
// Manages real-time pressure stream connection with auto-reconnect.

import { useEffect, useRef, useState, useCallback } from 'react';
import type { PressureFrame } from '../types';

const WS_BASE = `ws://${window.location.hostname}:8000`;
const RECONNECT_DELAY_MS = 2000;
const MAX_RECONNECT_ATTEMPTS = 10;

type ConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'error';

interface UsePressureStreamReturn {
  frame: PressureFrame | null;
  status: ConnectionStatus;
  reconnect: () => void;
  frameCount: number;
}

export function usePressureStream(patientId: string | null): UsePressureStreamReturn {
  const [frame, setFrame] = useState<PressureFrame | null>(null);
  const [status, setStatus] = useState<ConnectionStatus>('disconnected');
  const [frameCount, setFrameCount] = useState(0);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectCount = useRef(0);
  const reconnectTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mounted = useRef(true);

  const connect = useCallback(() => {
    if (!patientId || !mounted.current) return;

    // Clean up existing connection
    if (wsRef.current) {
      wsRef.current.onclose = null;
      wsRef.current.close();
    }

    setStatus('connecting');
    const url = `${WS_BASE}/ws/stream/${patientId}`;
    const ws = new WebSocket(url);
    wsRef.current = ws;

    ws.onopen = () => {
      if (!mounted.current) return;
      setStatus('connected');
      reconnectCount.current = 0;
    };

    ws.onmessage = (event: MessageEvent) => {
      if (!mounted.current) return;
      try {
        const data = JSON.parse(event.data as string) as PressureFrame;
        setFrame(data);
        setFrameCount(c => c + 1);
      } catch {
        // Ignore malformed frames
      }
    };

    ws.onerror = () => {
      if (!mounted.current) return;
      setStatus('error');
    };

    ws.onclose = () => {
      if (!mounted.current) return;
      setStatus('disconnected');
      wsRef.current = null;

      if (reconnectCount.current < MAX_RECONNECT_ATTEMPTS) {
        reconnectCount.current += 1;
        const delay = RECONNECT_DELAY_MS * Math.min(reconnectCount.current, 5);
        reconnectTimer.current = setTimeout(() => {
          if (mounted.current) connect();
        }, delay);
      }
    };
  }, [patientId]);

  const reconnect = useCallback(() => {
    reconnectCount.current = 0;
    connect();
  }, [connect]);

  useEffect(() => {
    mounted.current = true;
    connect();
    return () => {
      mounted.current = false;
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current);
      if (wsRef.current) {
        wsRef.current.onclose = null;
        wsRef.current.close();
      }
    };
  }, [connect]);

  return { frame, status, reconnect, frameCount };
}
