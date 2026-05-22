import { motion } from 'framer-motion';
import { useDemoStore } from '../store/useDemoStore';
import { T, methodColor } from '../theme';

const METHODS = [
  { key: 'flex',   label: 'FLEX',   icon: '★', desc: 'Specialised representations' },
  { key: 'fedavg', label: 'FedAvg', icon: '◎', desc: 'Global weight averaging' },
  { key: 'moon',   label: 'MOON',   icon: '◐', desc: 'Contrastive learning' },
] as const;

export default function PredictionTable() {
  const { inferResult, isInferring } = useDemoStore();
  const predictions = inferResult;
  const latencyMs = inferResult?.latency_ms ?? null;

  const bestKey = predictions
    ? (['flex', 'fedavg', 'moon'] as const)
        .reduce((a, b) => (predictions[b]?.confidence ?? 0) > (predictions[a]?.confidence ?? 0) ? b : a, 'flex' as const)
    : null;

  return (
    <div style={{
      borderRadius: 12, overflow: 'hidden',
      border: `1px solid ${T.border}`, background: T.bgCard,
    }}>
      <div style={{
        display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        padding: '8px 14px', borderBottom: `1px solid ${T.border}`,
      }}>
        <span style={{ fontFamily: T.mono, fontSize: T.sz.xxs, color: T.textMuted, letterSpacing: '0.1em' }}>
          PREDICTION COMPARISON
        </span>
        {latencyMs !== null && (
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: T.flex }}>⚡ {latencyMs}ms</span>
        )}
      </div>

      {isInferring && (
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 8, padding: '18px 0' }}>
          <div style={{
            width: 14, height: 14, borderRadius: '50%',
            border: `2px solid ${T.flex}`, borderTopColor: 'transparent',
            animation: 'spin 0.7s linear infinite',
          }} />
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: T.textMuted }}>Running inference on all 3 models…</span>
        </div>
      )}

      {!isInferring && !predictions && (
        <div style={{ padding: '20px 14px', textAlign: 'center', fontFamily: T.mono, fontSize: T.sz.xs, color: T.textFaint }}>
          Select an image from the gallery above
        </div>
      )}

      {!isInferring && predictions && METHODS.map((m, i) => {
        const p = predictions[m.key];
        if (!p) return null;
        const isBest = m.key === bestKey;
        const color = methodColor(m.key);
        return (
          <motion.div
            key={m.key}
            initial={{ opacity: 0, x: -10 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.1 }}
            style={{
              display: 'flex', alignItems: 'center', gap: 10,
              padding: '9px 14px',
              borderBottom: i < 2 ? `1px solid ${T.border}` : 'none',
              background: isBest ? `${color}0d` : 'transparent',
            }}
          >
            <span style={{ color, fontSize: 12, width: 14 }}>{m.icon}</span>
            <div style={{ minWidth: 52 }}>
              <div style={{ fontFamily: T.mono, fontSize: T.sz.xs, color, fontWeight: isBest ? 700 : 400 }}>{m.label}</div>
              <div style={{ fontFamily: T.mono, fontSize: 8, color: T.textFaint }}>{m.desc}</div>
            </div>
            <span style={{ flex: 1, fontFamily: T.mono, fontSize: T.sz.sm, color: T.textPrimary, fontWeight: isBest ? 600 : 400 }}>
              {p.prediction}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <div style={{ width: 72, height: 4, borderRadius: 2, background: T.bgBase, overflow: 'hidden' }}>
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${p.confidence * 100}%` }}
                  transition={{ delay: i * 0.1 + 0.1, duration: 0.5 }}
                  style={{ height: '100%', borderRadius: 2, background: color }}
                />
              </div>
              <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color, minWidth: 32, textAlign: 'right' }}>
                {Math.round(p.confidence * 100)}%
              </span>
              {isBest && <span style={{ fontFamily: T.mono, fontSize: 8, color, fontWeight: 700 }}>BEST</span>}
            </div>
          </motion.div>
        );
      })}
      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </div>
  );
}
