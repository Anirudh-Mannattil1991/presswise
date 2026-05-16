// PRESSWISE — usePatients Hook

import { useState, useEffect, useCallback } from 'react';
import { api } from '../services/api';
import type { Patient } from '../types';

export function usePatients() {
  const [patients, setPatients] = useState<Patient[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const fetchPatients = useCallback(async () => {
    try {
      const res = await api.getPatients();
      setPatients(res.patients);
      setError(null);
    } catch (e) {
      setError('Failed to load patients');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchPatients();
    const interval = setInterval(fetchPatients, 5000);
    return () => clearInterval(interval);
  }, [fetchPatients]);

  return { patients, loading, error, refetch: fetchPatients };
}
