import { motion } from 'framer-motion';
import { useDemoStore } from '../store/useDemoStore';
import { T, clientColor, methodColor } from '../theme';

const CLIENT_LABELS: Record<string, string> = {
  A: 'Domestic Animals', B: 'Large Vehicles', C: 'Wildlife',
  D: 'Transport', E: 'Out-of-Distribution',
};

export default function AnalysisStrip() {
  const { inferResult } = useDemoStore();
  if (!inferResult || !inferResult.nearest_client) return null;

  const nc = inferResult.nearest_client;
  const cc = nc.color;
  const failure = inferResult.cross_client_failure;
  const gt = inferResult.ground_truth_client;
  const trueLabel = inferResult.true_label;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      style={{
        borderRadius: 12, padding: 12, background: T.bgCard,
        border: `1px solid ${T.border}`, display: 'flex', flexDirection: 'column', gap: 8,
      }}
    >
      {/* True label & ground truth client */}
      <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textFaint }}>True label:</span>
        <span style={{ fontFamily: T.mono, fontSize: 10, color: T.textPrimary, fontWeight: 600 }}>
          {trueLabel}
        </span>
        {gt && (
          <>
            <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textFaint }}>→ Ground-truth client:</span>
            <span style={{
              fontFamily: T.mono, fontSize: 9, fontWeight: 700, padding: '1px 7px', borderRadius: 10,
              color: clientColor(gt), background: `${clientColor(gt)}15`, border: `1px solid ${clientColor(gt)}40`,
            }}>
              Client {gt}
            </span>
          </>
        )}
      </div>

      {/* Nearest client via embedding */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textMuted }}>Nearest client:</span>
          <span style={{
            fontFamily: T.mono, fontSize: 10, fontWeight: 700, padding: '2px 9px', borderRadius: 20,
            color: cc, background: `${cc}18`, border: `1px solid ${cc}50`,
          }}>
            Client {nc.id} · {CLIENT_LABELS[nc.id] ?? nc.label} · {Math.round(nc.sim_score * 100)}% sim
          </span>
        </div>
        <div style={{ fontFamily: T.mono, fontSize: 8, color: T.textFaint, fontStyle: 'italic', paddingLeft: 2 }}>
          {nc.explanation}
        </div>
      </div>

      {/* Similarity scores bar chart */}
      {nc.all_scores && (
        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end' }}>
          {Object.entries(nc.all_scores).map(([cid, score]) => {
            const c = clientColor(cid);
            const h = Math.round(score * 40);
            return (
              <div key={cid} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 2, flex: 1 }}>
                <span style={{ fontFamily: T.mono, fontSize: 8, color: c }}>{Math.round(score * 100)}</span>
                <div style={{ width: '100%', height: Math.max(4, h), background: c, borderRadius: '2px 2px 0 0', opacity: cid === nc.id ? 1 : 0.4 }} />
                <span style={{ fontFamily: T.mono, fontSize: 7, color: cid === nc.id ? c : T.textFaint, fontWeight: cid === nc.id ? 700 : 400 }}>{cid}</span>
              </div>
            );
          })}
        </div>
      )}

      {/* Robustness scores */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <span style={{ fontFamily: T.mono, fontSize: 9, color: T.textMuted }}>Method robustness:</span>
        {(['flex', 'fedavg', 'moon'] as const).map(m => {
          const conf = inferResult[m]?.confidence ?? 0;
          const score = Math.round(conf * 100);
          const mc = methodColor(m);
          return (
            <div key={m} style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
              <span style={{ fontFamily: T.mono, fontSize: 8, color: mc, fontWeight: 700 }}>{m.toUpperCase()}</span>
              <div style={{ width: 30, height: 4, borderRadius: 2, background: T.bgBase, overflow: 'hidden' }}>
                <div style={{ width: `${score}%`, height: '100%', background: mc }} />
              </div>
              <span style={{ fontFamily: T.mono, fontSize: 8, color: mc }}>{score}</span>
            </div>
          );
        })}
      </div>

      {/* Cross-client failure */}
      {failure && (
        <div style={{
          display: 'flex', gap: 7, padding: '7px 9px',
          background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.2)',
          borderRadius: 8,
        }}>
          <span style={{ fontSize: 12 }}>⚠</span>
          <span style={{ fontFamily: T.mono, fontSize: T.sz.xs, color: '#f87171', lineHeight: 1.4 }}>
            {failure}
          </span>
        </div>
      )}
    </motion.div>
  );
}
