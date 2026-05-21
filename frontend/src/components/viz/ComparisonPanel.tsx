import { useMemo } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  Legend, ResponsiveContainer,
} from 'recharts';
import { useStore, METHOD_META } from '../../store/useStore';
import { AggregationMode } from '../../store/types';
import { API_BASE } from '../../lib/api';

const STATUS_ICON: Record<string, string> = {
  pending: '○',
  running: '◉',
  done:    '✓',
  error:   '✗',
};

function MethodBadge({ method, status, finalMeanAcc, finalWorstAcc, color, error }:
  { method: AggregationMode; status: string; finalMeanAcc: number; finalWorstAcc: number; color: string; error?: string }) {
  const meta  = METHOD_META[method];
  const isRun = status === 'running';
  return (
    <div style={{
      borderRadius: 6,
      borderWidth: '1px 1px 1px 3px',
      borderStyle: 'solid',
      borderColor: status === 'done' ? color : status === 'error' ? 'var(--accent-red)' : 'var(--border)',
      padding: '8px 12px',
      background: isRun ? `${color}10` : 'var(--bg-elevated)',
      transition: 'all 0.3s ease',
      display: 'flex', alignItems: 'center', gap: 10,
    }}>
      <span style={{ color: status === 'error' ? 'var(--accent-red)' : color, fontSize: 16 }}>
        {STATUS_ICON[status] ?? '○'}
      </span>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div className="mono" style={{ fontWeight: 700, color: status === 'error' ? 'var(--accent-red)' : color, fontSize: 12 }}>
          {meta.label}
        </div>
        <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)' }}>{method}</div>
        {status === 'error' && error && (
          <div className="mono" style={{ fontSize: 9, color: 'var(--accent-red)', marginTop: 3, wordBreak: 'break-all' }}>
            {error.slice(0, 120)}
          </div>
        )}
      </div>
      {status === 'done' && (
        <div style={{ textAlign: 'right', flexShrink: 0 }}>
          <div className="mono" style={{ fontSize: 13, color, fontWeight: 700 }}>
            {(finalMeanAcc * 100).toFixed(1)}%
          </div>
          <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)' }}>
            worst {(finalWorstAcc * 100).toFixed(1)}%
          </div>
        </div>
      )}
      {status === 'running' && (
        <div className="mono" style={{ fontSize: 10, color, animation: 'pulse-slow 1s infinite', flexShrink: 0 }}>LIVE</div>
      )}
      {status === 'pending' && (
        <div className="mono" style={{ fontSize: 10, color: 'var(--text-faint)', flexShrink: 0 }}>waiting…</div>
      )}
    </div>
  );
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{
      background: 'var(--bg-elevated)', border: '1px solid var(--border)',
      borderRadius: 6, padding: '8px 12px', fontFamily: 'JetBrains Mono', fontSize: 11,
    }}>
      <div style={{ color: 'var(--text-muted)', marginBottom: 4 }}>Round {label}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} style={{ color: p.color, display: 'flex', gap: 8, justifyContent: 'space-between' }}>
          <span>{p.name}</span>
          <span style={{ fontWeight: 700 }}>{(p.value * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
};

export default function ComparisonPanel() {
  const comparisonResults = useStore(s => s.comparisonResults);
  const comparisonPhase   = useStore(s => s.comparisonPhase);
  const status            = useStore(s => s.status);
  const setComparisonActive = useStore(s => s.setComparisonActive);

  const chartData = useMemo(() => {
    const maxRounds = Math.max(...comparisonResults.map(r => r.rounds.length), 0);
    return Array.from({ length: maxRounds }, (_, i) => {
      const row: Record<string, any> = { round: i + 1 };
      for (const res of comparisonResults) {
        const snap = res.rounds[i];
        if (snap) {
          row[`${res.method}_mean`]  = snap.mean_acc;
          row[`${res.method}_worst`] = snap.worst_acc;
        }
      }
      return row;
    });
  }, [comparisonResults]);

  const winner = useMemo(() => {
    const done = comparisonResults.filter(r => r.status === 'done');
    if (!done.length) return null;
    return done.reduce((a, b) => a.finalMeanAcc > b.finalMeanAcc ? a : b);
  }, [comparisonResults]);

  const isDone = status === 'done' && comparisonResults.every(r => r.status === 'done' || r.status === 'error');

  const handleClose = () => {
    setComparisonActive(false);
  };

  return (
    <div style={{
      position: 'fixed', inset: 0, zIndex: 100,
      background: 'rgba(5,8,20,0.95)',
      backdropFilter: 'blur(12px)',
      display: 'flex', flexDirection: 'column',
      animation: 'fadeIn 0.3s ease',
    }}>

      {/* ── Header ── */}
      <div style={{
        padding: '14px 24px',
        borderBottom: '1px solid var(--border)',
        display: 'flex', alignItems: 'center', gap: 16,
        background: 'var(--bg-base)', flexShrink: 0,
      }}>
        <svg width={20} height={20} viewBox="0 0 20 20">
          <polygon points="10,2 13,8 19,8 14,12 16,18 10,14 4,18 6,12 1,8 7,8" fill="none" stroke="var(--accent-yellow)" strokeWidth={1.5} />
        </svg>
        <div>
          <div className="mono" style={{ fontWeight: 700, fontSize: 14, color: 'var(--accent-yellow)', letterSpacing: '0.06em' }}>
            METHOD COMPARISON
          </div>
          <div className="mono" style={{ fontSize: 10, color: 'var(--text-faint)' }}>
            FLEX · FedAvg · MOON — identical config, same data split, same random seed
          </div>
        </div>

        {comparisonPhase && !isDone && (
          <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8 }}>
            <div style={{ width: 8, height: 8, borderRadius: '50%', background: METHOD_META[comparisonPhase]?.color, animation: 'pulse-slow 1s infinite' }} />
            <span className="mono" style={{ fontSize: 11, color: METHOD_META[comparisonPhase]?.color }}>
              Running {METHOD_META[comparisonPhase]?.label}…
            </span>
          </div>
        )}

        {isDone && winner && (
          <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12 }}>
            <div className="mono" style={{ fontSize: 14, fontWeight: 800, color: winner.color }}>
              🏆 {winner.label} wins — {(winner.finalMeanAcc * 100).toFixed(1)}% mean acc
            </div>
          </div>
        )}

        <button
          className="btn btn-ghost"
          style={{ marginLeft: isDone || !comparisonPhase ? 'auto' : '0', padding: '5px 12px', fontSize: 11 }}
          onClick={handleClose}
        >
          ✕ Close
        </button>
      </div>

      {/* ── Content ── */}
      <div style={{ flex: 1, display: 'grid', gridTemplateColumns: '230px 1fr', overflow: 'hidden' }}>

        {/* Left — method cards */}
        <div style={{
          borderRight: '1px solid var(--border)',
          padding: 16,
          display: 'flex', flexDirection: 'column', gap: 10,
          overflowY: 'auto',
        }}>
          <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', letterSpacing: '0.1em', marginBottom: 4 }}>METHODS</div>
          {comparisonResults.map(res => (
            <MethodBadge
              key={res.method}
              method={res.method}
              status={res.status}
              finalMeanAcc={res.finalMeanAcc}
              finalWorstAcc={res.finalWorstAcc}
              color={res.color}
              error={res.error}
            />
          ))}

          {isDone && (
            <div style={{ marginTop: 12, padding: '10px 12px', background: 'var(--bg-elevated)', borderRadius: 6 }}>
              <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', letterSpacing: '0.1em', marginBottom: 8 }}>FINAL RANKING</div>
              {[...comparisonResults]
                .filter(r => r.status === 'done')
                .sort((a, b) => b.finalMeanAcc - a.finalMeanAcc)
                .map((r, i) => (
                  <div key={r.method} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 5, alignItems: 'center' }}>
                    <span className="mono" style={{ fontSize: 11, color: r.color, fontWeight: i === 0 ? 700 : 400 }}>
                      {i === 0 ? '🥇' : i === 1 ? '🥈' : '🥉'} {r.label}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: 'var(--text-muted)' }}>
                      {(r.finalMeanAcc * 100).toFixed(1)}% / {(r.finalWorstAcc * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              <div className="mono" style={{ fontSize: 8, color: 'var(--text-faint)', marginTop: 6 }}>mean% / worst%</div>
            </div>
          )}

          {!isDone && (
            <div style={{ marginTop: 'auto', padding: '8px 10px', background: 'rgba(59,158,255,0.06)', borderRadius: 5 }}>
              <div className="mono" style={{ fontSize: 9, color: 'var(--accent-blue)', lineHeight: 1.6 }}>
                Running {comparisonResults.filter(r => r.status === 'done').length} / {comparisonResults.length} methods…
              </div>
            </div>
          )}
        </div>

        {/* Right — charts */}
        <div style={{ display: 'flex', flexDirection: 'column', overflow: 'hidden', padding: '16px 16px 8px' }}>

          {chartData.length === 0 ? (
            <div style={{ flex: 1, display: 'flex', alignItems: 'center', justifyContent: 'center', flexDirection: 'column', gap: 12 }}>
              <div style={{ width: 36, height: 36, border: '3px solid var(--accent-yellow)', borderTopColor: 'transparent', borderRadius: '50%', animation: 'spin 1s linear infinite' }} />
              <div className="mono" style={{ color: 'var(--text-faint)', fontSize: 12 }}>Waiting for first round…</div>
            </div>
          ) : (
            <>
              <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', letterSpacing: '0.1em', marginBottom: 8 }}>
                MEAN ACCURACY — REAL-TIME RACE
              </div>
              {/* minHeight:200 prevents Recharts -1 size during initial flex layout */}
              <div style={{ minHeight: 200, flex: '3', width: '100%' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 4, right: 20, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="round" tick={{ fontFamily: 'JetBrains Mono', fontSize: 10, fill: 'var(--text-faint)' }} />
                    <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} tick={{ fontFamily: 'JetBrains Mono', fontSize: 10, fill: 'var(--text-faint)' }} domain={[0, 1]} />
                    <Tooltip content={<CustomTooltip />} />
                    <Legend wrapperStyle={{ fontFamily: 'JetBrains Mono', fontSize: 10 }} />
                    {comparisonResults.map(res => (
                      <Line key={`${res.method}_mean`} type="monotone" dataKey={`${res.method}_mean`}
                        name={`${res.label} (mean)`} stroke={res.color} strokeWidth={2.5} dot={false}
                        strokeDasharray={res.status === 'pending' ? '4 4' : undefined}
                        style={{ filter: `drop-shadow(0 0 4px ${res.color}60)` }} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              <div className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', letterSpacing: '0.1em', marginTop: 10, marginBottom: 8 }}>
                WORST-CASE CLIENT (FAIRNESS)
              </div>
              <div style={{ minHeight: 140, flex: '2', width: '100%' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={chartData} margin={{ top: 4, right: 20, left: 0, bottom: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis dataKey="round" tick={{ fontFamily: 'JetBrains Mono', fontSize: 10, fill: 'var(--text-faint)' }} />
                    <YAxis tickFormatter={v => `${(v * 100).toFixed(0)}%`} tick={{ fontFamily: 'JetBrains Mono', fontSize: 10, fill: 'var(--text-faint)' }} domain={[0, 1]} />
                    <Tooltip content={<CustomTooltip />} />
                    {comparisonResults.map(res => (
                      <Line key={`${res.method}_worst`} type="monotone" dataKey={`${res.method}_worst`}
                        name={`${res.label} (worst)`} stroke={res.color} strokeWidth={1.5} dot={false}
                        strokeDasharray="6 3" opacity={0.7} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>
      </div>

      {/* ── Footer ── */}
      <div style={{
        padding: '8px 24px', borderTop: '1px solid var(--border)',
        background: 'var(--bg-base)', display: 'flex', alignItems: 'center', gap: 12, flexShrink: 0,
      }}>
        <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)' }}>
          All methods · identical config · Dirichlet α={useStore(s => s.config.dirichlet_alpha)} · same seed
        </span>
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 8 }}>
          {!isDone && (
            <button className="btn btn-danger" style={{ fontSize: 11 }}
              onClick={() => fetch(`${API_BASE}/api/experiment/stop`, { method: 'POST' })}>
              ■ Stop Comparison
            </button>
          )}
          {isDone && (
            <button className="btn btn-ghost" style={{ fontSize: 11 }} onClick={handleClose}>
              ↩ Back to Observatory
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
