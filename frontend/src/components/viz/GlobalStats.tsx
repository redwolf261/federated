import { useMemo } from 'react';
import { useStore } from '../../store/useStore';

function Gauge({ value, label, color }: { value: number; label: string; color: string }) {
  const pct = Math.min(100, value * 100);
  const r = 28, circ = 2 * Math.PI * r;
  const dash = (pct / 100) * circ * 0.75;
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4 }}>
      <svg width={72} height={54} viewBox="0 0 72 54">
        <circle cx={36} cy={40} r={r} fill="none" stroke="var(--bg-elevated)" strokeWidth={5}
          strokeDasharray={`${circ * 0.75} ${circ}`} strokeLinecap="round" transform="rotate(135, 36, 40)" />
        <circle cx={36} cy={40} r={r} fill="none" stroke={color} strokeWidth={5}
          strokeDasharray={`${dash} ${circ}`} strokeLinecap="round" transform="rotate(135, 36, 40)"
          style={{ transition: 'stroke-dasharray 0.5s ease', filter: `drop-shadow(0 0 4px ${color})` }} />
        <text x={36} y={38} textAnchor="middle" dominantBaseline="middle"
          fill={color} fontSize={11} fontFamily="JetBrains Mono" fontWeight={700}>
          {pct.toFixed(0)}%
        </text>
      </svg>
      <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', textAlign: 'center', letterSpacing: '0.06em' }}>
        {label}
      </div>
    </div>
  );
}

export default function GlobalStats() {
  const history      = useStore(s => s.history);
  const status       = useStore(s => s.status);
  const currentRound = useStore(s => s.currentRound);
  const totalRounds  = useStore(s => s.totalRounds);
  const wsStatus     = useStore(s => s.wsStatus);
  const config       = useStore(s => s.config);

  const latest = history[history.length - 1];
  const meanAcc  = latest?.mean_acc  ?? 0;
  const worstAcc = latest?.worst_acc ?? 0;
  const p10Acc   = latest?.p10_acc   ?? 0;
  const roundProgress = totalRounds > 0 ? currentRound / totalRounds : 0;

  const c2sTotal = useMemo(
    () => history.reduce((s, h) => s + (h.communication?.c2s_bytes ?? 0), 0),
    [history]
  );

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 1, height: '100%', overflow: 'auto' }}>

      {/* Status */}
      <div className="panel" style={{ flexShrink: 0 }}>
        <div className="panel-header">
          <span className="dot" style={{
            background: status === 'running' ? 'var(--accent-green)' : 'var(--text-faint)',
            animation: status === 'running' ? 'pulse-slow 1.5s infinite' : 'none',
          }} />
          Status
        </div>
        <div style={{ padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span className={`badge badge-${status}`}>{status.toUpperCase()}</span>
            <span className="mono" style={{ fontSize: 10, color: wsStatus === 'connected' ? 'var(--accent-green)' : 'var(--accent-red)' }}>
              ● WS {wsStatus}
            </span>
          </div>
          <div>
            <div className="mono" style={{ fontSize: 10, color: 'var(--text-faint)', marginBottom: 4 }}>
              Round {currentRound} / {totalRounds || '—'}
            </div>
            <div style={{ height: 4, background: 'var(--bg-elevated)', borderRadius: 2 }}>
              <div style={{
                height: '100%', width: `${roundProgress * 100}%`,
                background: 'linear-gradient(90deg, var(--accent-blue), var(--accent-cyan))',
                borderRadius: 2, transition: 'width 0.5s ease',
              }} />
            </div>
          </div>
          <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)' }}>
            {config.aggregation_mode.toUpperCase()} · α={config.dirichlet_alpha} · {config.num_clients}c
          </div>
        </div>
      </div>

      {/* Gauges */}
      <div className="panel" style={{ flexShrink: 0 }}>
        <div className="panel-header">
          <span className="dot" style={{ background: 'var(--accent-blue)', boxShadow: '0 0 6px var(--accent-blue)' }} />
          Accuracy
        </div>
        <div style={{ padding: '8px 12px', display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6 }}>
          <Gauge value={meanAcc}  label="MEAN"  color="var(--accent-blue)" />
          <Gauge value={worstAcc} label="WORST" color="var(--accent-red)" />
          <Gauge value={p10Acc}   label="P10"   color="var(--accent-orange)" />
        </div>
        {latest && (
          <div style={{ padding: '0 12px 8px', textAlign: 'center' }}>
            <span className="mono" style={{ fontSize: 10, color: 'var(--text-faint)' }}>
              gap: <span style={{ color: 'var(--accent-red)' }}>{((meanAcc - worstAcc) * 100).toFixed(1)}pp</span>
            </span>
          </div>
        )}
      </div>

      {/* Communication */}
      <div className="panel" style={{ flexShrink: 0 }}>
        <div className="panel-header">
          <span className="dot" style={{ background: 'var(--accent-orange)', boxShadow: '0 0 6px var(--accent-orange)' }} />
          Communication
        </div>
        <div style={{ padding: '8px 12px', display: 'flex', flexDirection: 'column', gap: 5 }}>
          {[
            { label: 'C→S total', value: `${(c2sTotal / 1024).toFixed(0)} KB`, color: 'var(--accent-blue)' },
            { label: 'Last round', value: latest ? `${((latest.communication.c2s_bytes + latest.communication.s2c_bytes) / 1024).toFixed(0)} KB` : '—', color: 'var(--accent-cyan)' },
          ].map(row => (
            <div key={row.label} style={{ display: 'flex', justifyContent: 'space-between' }}>
              <span className="mono" style={{ fontSize: 10, color: 'var(--text-faint)' }}>{row.label}</span>
              <span className="mono" style={{ fontSize: 10, color: row.color }}>{row.value}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
