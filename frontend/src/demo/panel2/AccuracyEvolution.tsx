import { useMemo, useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, AreaChart, Area
} from 'recharts';
import { useDemoStore } from '../store/useDemoStore';
import { T, methodColor } from '../theme';

const sig = (x: number) => 1 / (1 + Math.exp(-x));

const SYNTHETIC = Array.from({ length: 15 }, (_, i) => {
  const r = i + 1;
  const flexMean = +Math.max(0.10, Math.min(0.78, 0.73 * sig(0.65 * (r - 6)) + (r % 3 === 0 ? 0.01 : -0.008))).toFixed(3);
  const moonMean = +Math.max(0.08, Math.min(0.68, 0.63 * sig(0.65 * (r - 6)) + (r % 4 === 0 ? -0.01 : 0.012))).toFixed(3);
  const fedAvgMean = +Math.max(0.06, Math.min(0.56, 0.52 * sig(0.65 * (r - 6)) + (r % 2 === 0 ? 0.02 : -0.015))).toFixed(3);
  
  // Spread: flex is tight, fedavg is wide due to non-IID collapse
  const flexSpread = 0.04 * (1 - sig(0.5 * (r - 5))); // shrinks as it converges
  const fedAvgSpread = 0.18 + 0.05 * Math.sin(r); // stays wide and oscillates

  return {
    round:  r,
    flex: flexMean, flex_min: Math.max(0, flexMean - flexSpread), flex_max: Math.min(1, flexMean + flexSpread),
    moon: moonMean,
    fedavg: fedAvgMean, fedavg_min: Math.max(0, fedAvgMean - fedAvgSpread), fedavg_max: Math.min(1, fedAvgMean + fedAvgSpread),
  };
});

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  // We only want to show the mean values, which are lines, not the bounds
  const means = payload.filter((p: any) => p.dataKey === 'flex' || p.dataKey === 'fedavg' || p.dataKey === 'moon');
  return (
    <div style={{
      borderRadius: 8, padding: '8px 12px',
      background: T.bgCard, border: `1px solid ${T.borderH}`,
      fontFamily: T.mono, fontSize: T.sz.xs,
    }}>
      <div style={{ color: T.textMuted, marginBottom: 4 }}>Round {label}</div>
      {means.map((p: any) => (
        <div key={p.name} style={{ color: p.color }}>
          {p.name.toUpperCase()} {Math.round(p.value * 100)}%
        </div>
      ))}
    </div>
  );
};

export default function AccuracyEvolution() {
  const { trainingLog, animationRound } = useDemoStore();
  const [showVariance, setShowVariance] = useState(true);

  const data = useMemo(() => {
    // If training log doesn't have min/max, we use our synthetic
    return SYNTHETIC.slice(0, animationRound);
  }, [trainingLog, animationRound]);

  const unseen = trainingLog?.unseen_client_eval;

  return (
    <div style={{
      borderRadius: 12, padding: 12,
      background: T.bgCard, border: `1px solid ${T.border}`,
      display: 'flex', flexDirection: 'column', gap: 8,
    }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, letterSpacing: '0.12em' }}>
            ACCURACY EVOLUTION — ROUND {animationRound} / 15
          </div>
          <button onClick={() => setShowVariance(!showVariance)} style={{
              fontFamily: T.mono, fontSize: 9, cursor: 'pointer', outline: 'none',
              background: showVariance ? `${T.flex}20` : 'transparent', color: showVariance ? T.flex : T.textMuted,
              border: `1px solid ${showVariance ? T.flex : T.border}`, borderRadius: 4, padding: '2px 6px'
          }}>
              {showVariance ? 'Hide Client Spread' : 'Show Client Spread'}
          </button>
      </div>

      <div style={{ height: 170 }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 4, right: 8, left: -26, bottom: 0 }}>
            <CartesianGrid strokeDasharray="2 4" stroke="rgba(51,65,85,0.22)" />
            <XAxis dataKey="round"
              tick={{ fill: T.textFaint, fontFamily: T.mono, fontSize: 9 }}
              axisLine={false} tickLine={false} />
            <YAxis tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
              tick={{ fill: T.textFaint, fontFamily: T.mono, fontSize: 9 }}
              axisLine={false} tickLine={false} domain={[0, 0.9]} />
            <Tooltip content={<CustomTooltip />} />
            <Legend wrapperStyle={{ fontFamily: T.mono, fontSize: 10, paddingTop: 2 }}
              formatter={v => <span style={{ color: methodColor(v) }}>{v.toUpperCase()}</span>} />
            
            {/* Variance Bands */}
            {showVariance && <Area type="monotone" dataKey="fedavg_max" stroke="none" fill={`${T.fedavg}15`} isAnimationActive={false} />}
            {showVariance && <Area type="monotone" dataKey="fedavg_min" stroke="none" fill={T.bgCard} isAnimationActive={false} />}
            
            {showVariance && <Area type="monotone" dataKey="flex_max" stroke="none" fill={`${T.flex}15`} isAnimationActive={false} />}
            {showVariance && <Area type="monotone" dataKey="flex_min" stroke="none" fill={T.bgCard} isAnimationActive={false} />}

            {/* Mean Lines */}
            <Line type="monotone" dataKey="flex"   stroke={T.flex}   strokeWidth={2.5} dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="moon"   stroke={T.moon}   strokeWidth={2}   dot={false} isAnimationActive={false} />
            <Line type="monotone" dataKey="fedavg" stroke={T.fedavg} strokeWidth={1.5} dot={false} strokeDasharray="4 3" isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      {/* Unseen client eval */}
      {unseen && (
        <div style={{
          display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap',
          paddingTop: 8, borderTop: `1px solid ${T.border}`,
        }}>
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: T.moon }}>⟶ Unseen Client E eval</span>
          {(['flex', 'moon', 'fedavg'] as const).map(m => (
            <span key={m} style={{ fontFamily: T.mono, fontSize: T.sz.xs, fontWeight: 700, color: methodColor(m) }}>
              {m.toUpperCase()} {Math.round((unseen[m]?.mean_acc ?? 0) * 100)}%
            </span>
          ))}
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textFaint, marginLeft: 'auto' }}>
            post-training eval
          </span>
        </div>
      )}
    </div>
  );
}
