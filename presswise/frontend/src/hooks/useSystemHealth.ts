// PRESSWISE — useSystemHealth Hook

import { useState, useEffect } from 'react';
import { api } from '../services/api';
import type { SystemHealth } from '../types';

export function useSystemHealth() {
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const fetchHealth = async () => {
      try {
        const data = await api.getSystemHealth();
        setHealth(data);
        setConnected(true);
      } catch {
        setConnected(false);
      }
    };

    fetchHealth();
    const interval = setInterval(fetchHealth, 3000);
    return () => clearInterval(interval);
  }, []);

  return { health, connected };
}
