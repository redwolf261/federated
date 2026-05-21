import { useWebSocket } from '../../lib/api';
import { useStore } from '../../store/useStore';
import ControlPanel from '../controls/ControlPanel';
import ClientTopologyGraph from '../viz/ClientTopologyGraph';
import AccuracyStream from '../viz/AccuracyStream';
import DriftHeatmap from '../viz/DriftHeatmap';
import ClientMetricCards from '../viz/ClientMetricCards';
import GlobalStats from '../viz/GlobalStats';
import EventLog from '../viz/EventLog';
import ComparisonPanel from '../viz/ComparisonPanel';

export default function ObservatoryDashboard() {
  useWebSocket();

  const status           = useStore(s => s.status);
  const currentRound     = useStore(s => s.currentRound);
  const totalRounds      = useStore(s => s.totalRounds);
  const wsStatus         = useStore(s => s.wsStatus);
  const comparisonActive = useStore(s => s.comparisonActive);

  return (
    <div style={{
      height: '100vh',
      display: 'grid',
      gridTemplateRows: '44px 1fr 200px',
      gridTemplateColumns: '248px 1fr 268px',
      background: 'var(--bg-void)',
      gap: 1,
      overflow: 'hidden',
    }}>

      {/* ── TOP BAR ── */}
      <header style={{
        gridColumn: '1 / -1',
        background: 'var(--bg-base)',
        borderBottom: '1px solid var(--border)',
        display: 'flex', alignItems: 'center',
        padding: '0 16px', gap: 16, zIndex: 10,
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <svg width={18} height={18} viewBox="0 0 18 18">
            <circle cx={9} cy={9} r={8} fill="none" stroke="var(--accent-cyan)" strokeWidth={1.5} />
            <circle cx={9} cy={9} r={3} fill="var(--accent-cyan)" />
            {([[9,1,9,5],[9,13,9,17],[1,9,5,9],[13,9,17,9]] as [number,number,number,number][]).map(([x1,y1,x2,y2], i) => (
              <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--accent-cyan)" strokeWidth={1.5} />
            ))}
          </svg>
          <span className="mono" style={{ fontSize: 13, fontWeight: 700, color: 'var(--accent-cyan)', letterSpacing: '0.04em' }}>
            FL OBSERVATORY
          </span>
        </div>

        <div style={{ width: 1, height: 20, background: 'var(--border)' }} />

        <span className={`badge badge-${status}`}>
          {status === 'running' && (
            <span style={{ display: 'inline-block', width: 6, height: 6, borderRadius: '50%', background: 'currentColor', marginRight: 4, animation: 'pulse-slow 1.5s infinite' }} />
          )}
          {status.toUpperCase()}
        </span>

        {totalRounds > 0 && !comparisonActive && (
          <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
            Round <span style={{ color: 'var(--accent-blue)' }}>{currentRound}</span>
            <span style={{ color: 'var(--text-faint)' }}> / {totalRounds}</span>
          </span>
        )}

        {comparisonActive && (
          <span className="mono" style={{ fontSize: 11, color: 'var(--accent-yellow)' }}>
            ⚡ COMPARISON MODE — FLEX · FedAvg · MOON
          </span>
        )}

        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="mono" style={{ fontSize: 10, color: wsStatus === 'connected' ? 'var(--accent-green)' : wsStatus === 'connecting' ? 'var(--accent-yellow)' : 'var(--accent-red)' }}>
            ● {wsStatus === 'connected' ? 'LIVE' : wsStatus.toUpperCase()}
          </span>
          <span className="mono" style={{ fontSize: 10, color: 'var(--text-faint)' }}>localhost:8000</span>
        </div>
      </header>

      {/* ── LEFT ── */}
      <aside style={{ background: 'var(--bg-base)', borderRight: '1px solid var(--border)', overflow: 'auto', padding: 6 }}>
        <ControlPanel />
      </aside>

      {/* ── CENTER ── */}
      <main style={{ display: 'grid', gridTemplateRows: '1fr 1fr', gap: 1, overflow: 'hidden', padding: 1 }}>
        <ClientTopologyGraph />
        <AccuracyStream />
      </main>

      {/* ── RIGHT ── */}
      <aside style={{
        background: 'var(--bg-base)', borderLeft: '1px solid var(--border)',
        overflow: 'hidden', display: 'grid', gridTemplateRows: 'auto 1fr', gap: 1, padding: 1,
      }}>
        <GlobalStats />
        <ClientMetricCards />
      </aside>

      {/* ── BOTTOM ── */}
      <footer style={{
        gridColumn: '1 / -1',
        background: 'var(--bg-base)', borderTop: '1px solid var(--border)',
        display: 'grid', gridTemplateColumns: '1fr 280px', gap: 1,
        overflow: 'hidden', padding: 1,
      }}>
        <DriftHeatmap />
        <EventLog />
      </footer>

      {/* ── COMPARISON OVERLAY ── */}
      {comparisonActive && <ComparisonPanel />}
    </div>
  );
}
