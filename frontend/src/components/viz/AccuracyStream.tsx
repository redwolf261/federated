import { useMemo } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from 'recharts';
import { useStore } from '../../store/useStore';

const COLORS = ['#3b9eff','#22d39a','#ff8c42','#a78bfa','#ff4d6d','#fbbf24','#00d4ff','#f472b6','#34d399','#fb923c'];

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div style={{ background: 'var(--bg-elevated)', border: '1px solid var(--border-bright)', borderRadius: 8, padding: '8px 12px', fontFamily: 'JetBrains Mono', fontSize: 11 }}>
      <div style={{ color: 'var(--text-muted)', marginBottom: 4 }}>Round {label}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} style={{ color: p.color }}>
          {p.name}: {(p.value * 100).toFixed(1)}%
        </div>
      ))}
    </div>
  );
};

export default function AccuracyStream() {
  const history = useStore(s => s.history);

  const { data, clientKeys } = useMemo(() => {
    if (!history.length) return { data: [], clientKeys: [] };

    const allClientIds = new Set<string>();
    history.forEach(h => Object.keys(h.client_accuracies).forEach(k => allClientIds.add(k)));
    const clientKeys = Array.from(allClientIds).sort((a, b) => Number(a) - Number(b));

    const data = history.map(h => ({
      round: h.round,
      mean: h.mean_acc,
      worst: h.worst_acc,
      ...Object.fromEntries(clientKeys.map(k => [`c${k}`, h.client_accuracies[k] ?? null])),
    }));

    return { data, clientKeys };
  }, [history]);

  const [showClients, setShowClients] = useMemo(() => {
    let v = false;
    return [v, (nv: boolean) => { v = nv; }];
  }, []);

  return (
    <div className="panel" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      <div className="panel-header">
        <span className="dot" style={{ background: 'var(--accent-green)', boxShadow: '0 0 6px var(--accent-green)' }} />
        Accuracy Stream
        <span className="mono" style={{ fontSize: 10, color: 'var(--text-faint)', marginLeft: 'auto' }}>
          {history.length} rounds recorded
        </span>
      </div>
      <div style={{ flex: 1, minHeight: 0, padding: '8px 4px 4px' }}>
        {!data.length ? (
          <div style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-faint)', fontFamily: 'JetBrains Mono', fontSize: 11 }}>
            No data yet — start an experiment
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={data} margin={{ top: 4, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 6" stroke="rgba(99,140,180,0.07)" />
              <XAxis dataKey="round" tick={{ fill: 'var(--text-faint)', fontFamily: 'JetBrains Mono', fontSize: 9 }} axisLine={false} tickLine={false} />
              <YAxis domain={[0, 1]} tickFormatter={v => `${(v * 100).toFixed(0)}%`}
                tick={{ fill: 'var(--text-faint)', fontFamily: 'JetBrains Mono', fontSize: 9 }} axisLine={false} tickLine={false} />
              <Tooltip content={<CustomTooltip />} />
              <ReferenceLine y={0.5} stroke="rgba(255,77,109,0.2)" strokeDasharray="4 3" />
              <Line type="monotone" dataKey="mean" name="Mean" stroke="#3b9eff" strokeWidth={2.5} dot={false} isAnimationActive={false} />
              <Line type="monotone" dataKey="worst" name="Worst" stroke="#ff4d6d" strokeWidth={1.5} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
              {clientKeys.slice(0, 8).map((k, i) => (
                <Line key={k} type="monotone" dataKey={`c${k}`} name={`Client ${k}`}
                  stroke={COLORS[i % COLORS.length]} strokeWidth={1} strokeOpacity={0.4}
                  dot={false} isAnimationActive={false} />
              ))}
              <Legend wrapperStyle={{ fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--text-muted)', paddingTop: 4 }} />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
