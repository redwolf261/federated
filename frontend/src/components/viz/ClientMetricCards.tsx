import { useMemo } from 'react';
import { useStore } from '../../store/useStore';

const CLUSTER_COLORS = ['#3b9eff','#22d39a','#ff8c42','#a78bfa','#ff4d6d','#fbbf24','#00d4ff','#f472b6'];

function AccBar({ value, max, color }: { value: number; max: number; color: string }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div style={{ height: 4, background: 'var(--bg-elevated)', borderRadius: 2, overflow: 'hidden', flex: 1 }}>
      <div style={{ height: '100%', width: `${pct}%`, background: color, borderRadius: 2, transition: 'width 0.4s ease' }} />
    </div>
  );
}

export default function ClientMetricCards() {
  const clientMetrics      = useStore(s => s.clientMetrics);
  const partition          = useStore(s => s.partition);
  const clusterAssignments = useStore(s => s.clusterAssignments);

  const clients = useMemo(
    () => Object.keys(clientMetrics).sort((a, b) => Number(a) - Number(b)),
    [clientMetrics]
  );

  if (!clients.length) {
    return (
      <div className="panel" style={{ height: '100%' }}>
        <div className="panel-header"><span className="dot" />Client Metrics</div>
        <div style={{ padding: 16, color: 'var(--text-faint)', fontFamily: 'JetBrains Mono', fontSize: 11, textAlign: 'center', marginTop: 20 }}>
          No clients yet
        </div>
      </div>
    );
  }

  const maxLoss = Math.max(...clients.map(id => clientMetrics[id]?.loss ?? 0), 1);

  return (
    <div className="panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="panel-header">
        <span className="dot" />Client Metrics
        <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', marginLeft: 'auto' }}>
          {clients.length} active
        </span>
      </div>
      <div style={{ flex: 1, overflow: 'auto', padding: '6px 8px', display: 'flex', flexDirection: 'column', gap: 5 }}>
        {clients.map((id, i) => {
          const m = clientMetrics[id];
          const clusterId = clusterAssignments[i] ?? m?.cluster_id ?? 0;
          const color = CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
          const p = partition[id];
          const numSamples = p?.num_samples ?? '?';
          const topClasses = p?.class_distribution
            ? Object.entries(p.class_distribution).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, v]) => `${k}:${v}`).join(' ')
            : '';
          return (
            <div key={id} style={{
              background: 'var(--bg-elevated)',
              border: `1px solid ${color}30`,
              borderLeft: `3px solid ${color}`,
              borderRadius: 6, padding: '7px 10px',
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                <span className="mono" style={{ fontSize: 11, fontWeight: 700, color }}>C{id}</span>
                <span style={{ fontSize: 9, fontFamily: 'JetBrains Mono', color, background: `${color}18`, border: `1px solid ${color}40`, borderRadius: 3, padding: '1px 5px' }}>
                  Cluster {clusterId}
                </span>
                <span className="mono" style={{ marginLeft: 'auto', fontSize: 11, color: (m?.accuracy ?? 0) > 0.6 ? 'var(--accent-green)' : 'var(--accent-orange)', fontWeight: 700 }}>
                  {((m?.accuracy ?? 0) * 100).toFixed(1)}%
                </span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', width: 22 }}>ACC</span>
                  <AccBar value={m?.accuracy ?? 0} max={1} color={color} />
                  <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', width: 32, textAlign: 'right' }}>{((m?.accuracy ?? 0) * 100).toFixed(0)}%</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', width: 22 }}>LOSS</span>
                  <AccBar value={m?.loss ?? 0} max={maxLoss} color="var(--accent-orange)" />
                  <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', width: 32, textAlign: 'right' }}>{(m?.loss ?? 0).toFixed(2)}</span>
                </div>
                {(m?.agg_damage ?? 0) > 0 && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="mono" style={{ fontSize: 9, color: 'var(--text-faint)', width: 22 }}>DMG</span>
                    <AccBar value={m?.agg_damage ?? 0} max={50} color="var(--accent-red)" />
                    <span className="mono" style={{ fontSize: 9, color: 'var(--accent-red)', width: 32, textAlign: 'right' }}>{(m?.agg_damage ?? 0).toFixed(1)}</span>
                  </div>
                )}
              </div>
              {topClasses && (
                <div className="mono" style={{ fontSize: 8, color: 'var(--text-faint)', marginTop: 4 }}>
                  {numSamples} samples · {topClasses}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
