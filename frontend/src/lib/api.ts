import { useEffect, useRef } from 'react';
import { useStore } from '../store/useStore';
import { WsEvent } from '../store/types';

// FastAPI runs on port 8000 — CORS is open for all origins
export const API_BASE = 'http://localhost:8000';
export const WS_URL   = 'ws://localhost:8000/ws';

const RECONNECT_MS  = 2500;
const MAX_ATTEMPTS  = 20;

export function useWebSocket() {
  const setWsStatus   = useStore(s => s.setWsStatus);
  const handleWsEvent = useStore(s => s.handleWsEvent);
  const wsRef         = useRef<WebSocket | null>(null);
  const attemptsRef   = useRef(0);
  const mountedRef    = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    let timer: ReturnType<typeof setTimeout>;

    function connect() {
      if (!mountedRef.current) return;
      if (attemptsRef.current >= MAX_ATTEMPTS) { setWsStatus('error'); return; }

      setWsStatus('connecting');

      let ws: WebSocket;
      try { ws = new WebSocket(WS_URL); }
      catch { 
        attemptsRef.current++;
        timer = setTimeout(connect, RECONNECT_MS);
        return;
      }
      wsRef.current = ws;

      ws.onopen = () => {
        attemptsRef.current = 0;
        setWsStatus('connected');
      };

      ws.onmessage = (evt) => {
        try {
          const data: WsEvent = JSON.parse(evt.data as string);
          handleWsEvent(data);
        } catch { /* ignore malformed frames */ }
      };

      ws.onerror = () => { setWsStatus('error'); };

      ws.onclose = () => {
        if (!mountedRef.current) return;
        setWsStatus('disconnected');
        attemptsRef.current++;
        timer = setTimeout(connect, RECONNECT_MS);
      };
    }

    connect();

    return () => {
      mountedRef.current = false;
      clearTimeout(timer);
      wsRef.current?.close(1000, 'unmount');
    };
  }, []);  // eslint-disable-line react-hooks/exhaustive-deps
}

// ── REST helpers ──────────────────────────────────────────────────
async function post(path: string, body?: unknown) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  // Handle non-JSON or empty responses gracefully
  const text = await res.text();
  try { return text ? JSON.parse(text) : { ok: res.ok }; }
  catch { return { ok: res.ok, raw: text }; }
}

async function get(path: string) {
  const res = await fetch(`${API_BASE}${path}`);
  return res.json();
}

export const apiStart  = (config: Record<string, unknown>) => post('/api/experiment/start', config);
export const apiStop   = () => post('/api/experiment/stop');
export const apiReset  = () => post('/api/experiment/reset');
export const apiStatus = () => get('/api/status');
export const apiComparison = (config: Record<string, unknown>) => post('/api/comparison/start', config);
