import { useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useDemoStore } from './store/useDemoStore';
import {
  fetchStatus, fetchEcosystem, fetchClientGallery,
  fetchStory, runInfer, imageUrl
} from './lib/demoApi';
import { T } from './theme';
import DatasetGallery from './panel1/DatasetGallery';
import CorruptionControls from './panel1/CorruptionControls';
import PredictionTable from './panel1/PredictionTable';
import AnalysisStrip from './panel1/AnalysisStrip';
import ClientEcosystem from './panel2/ClientEcosystem';
import TrainingAnimator from './panel2/TrainingAnimator';
import AccuracyEvolution from './panel2/AccuracyEvolution';
import StoryBanner from './StoryBanner';
import type { TrainingLog } from './store/useDemoStore';

export default function DemoShell() {
  const {
    selectedImageId, corruptionType, corruptionSeverity,
    setEcosystem, setGallery, setSystemStatus, setTrainingLog,
    setInferring, setInferResult, setStoryText, selectedClientId,
    systemReady, mockMode,
  } = useDemoStore();

  // ── Bootstrap on mount ──────────────────────────────────────────────────
  useEffect(() => {
    const init = async () => {
      // Poll status until ready (max 30s)
      for (let i = 0; i < 15; i++) {
        const status = await fetchStatus().catch(() => null);
        if (status?.ready) {
          setSystemStatus(status.ready, status.mock_mode);
          break;
        }
        await new Promise(r => setTimeout(r, 2000));
      }
      // Load ecosystem
      const eco = await fetchEcosystem().catch(() => ({}));
      setEcosystem(eco);
      // Load initial gallery for default client
      const gallery = await fetchClientGallery('A', 20).catch(() => []);
      setGallery(gallery);
      // Load training history
      const story = await fetchStory().catch(() => null);
      if (story && (story as any).rounds) setTrainingLog(story as unknown as TrainingLog);
    };
    init();
  }, []);

  // ── Reload gallery when client changes ──────────────────────────────────
  useEffect(() => {
    fetchClientGallery(selectedClientId, 20)
      .then(g => setGallery(g))
      .catch(() => {});
  }, [selectedClientId]);

  // ── Run inference when image or corruption changes ──────────────────────
  const runInference = useCallback(async () => {
    if (selectedImageId === null) return;
    setInferring(true);
    try {
      const result = await runInfer(selectedImageId, corruptionType, corruptionSeverity);
      setInferResult(result);
      setStoryText(buildStory(result));
    } catch (e) {
      console.error('Inference error:', e);
      setInferring(false);
    }
  }, [selectedImageId, corruptionType, corruptionSeverity]);

  useEffect(() => { runInference(); }, [runInference]);

  return (
    <div style={{
      display: 'flex', flexDirection: 'column',
      height: '100vh', width: '100vw', overflow: 'hidden',
      background: T.bgBase, color: T.textPrimary, fontFamily: T.sans,
    }}>
      {/* ── NavBar ── */}
      <nav style={{
        display: 'flex', alignItems: 'center', gap: 10,
        padding: '9px 18px', flexShrink: 0,
        borderBottom: `1px solid ${T.border}`,
        background: T.bgPanel,
      }}>
        <span style={{ color: '#fbbf24', fontFamily: T.mono, fontSize: 11, fontWeight: 700, letterSpacing: '0.12em' }}>
          ⬡ FL OBSERVATORY
        </span>
        <span style={{ color: T.textFaint }}>|</span>
        <span style={{ fontFamily: T.mono, fontSize: 10, color: T.textMuted }}>
          CIFAR-10 Federated Ecosystem Demo
        </span>
        <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 10 }}>
          {/* System status badge */}
          <span style={{
            fontFamily: T.mono, fontSize: 9, padding: '2px 8px', borderRadius: 10,
            background: systemReady ? 'rgba(34,211,154,0.12)' : 'rgba(251,191,36,0.12)',
            color: systemReady ? T.cA : '#fbbf24',
            border: `1px solid ${systemReady ? T.cA : '#fbbf24'}50`,
          }}>
            {systemReady ? (mockMode ? '● MOCK MODE' : '● LIVE') : '◌ LOADING…'}
          </span>
          <Link to="/" style={{
            fontFamily: T.mono, fontSize: 10, color: T.textMuted, textDecoration: 'none',
          }}>
            ← Observatory
          </Link>
        </div>
      </nav>

      {/* ── Two Panels ── */}
      <div style={{ display: 'flex', flex: 1, minHeight: 0, overflow: 'hidden' }}>

        {/* Panel 1 — Dataset Interaction */}
        <motion.div
          initial={{ opacity: 0, x: -16 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.35 }}
          style={{
            width: '44%', flexShrink: 0,
            display: 'flex', flexDirection: 'column', gap: 10,
            padding: '12px 14px', overflowY: 'auto',
            borderRight: `1px solid ${T.border}`,
            background: T.bgPanel,
          }}
        >
          <div style={{ fontFamily: T.mono, fontSize: 9, color: T.textFaint, letterSpacing: '0.14em' }}>
            PANEL 1 — DATASET INTERACTION
          </div>
          <DatasetGallery />
          <CorruptionControls />
          <PredictionTable />
          <AnalysisStrip />
        </motion.div>

        {/* Panel 2 — Federation Visualization */}
        <motion.div
          initial={{ opacity: 0, x: 16 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.35, delay: 0.08 }}
          style={{
            flex: 1, minWidth: 0,
            display: 'flex', flexDirection: 'column', gap: 10,
            padding: '12px 14px', overflowY: 'auto',
            background: T.bgBase,
          }}
        >
          <div style={{ fontFamily: T.mono, fontSize: 9, color: T.textFaint, letterSpacing: '0.14em' }}>
            PANEL 2 — FEDERATED LEARNING VISUALIZATION
          </div>
          <ClientEcosystem />
          <TrainingAnimator />
          <AccuracyEvolution />
        </motion.div>
      </div>

      <StoryBanner />
    </div>
  );
}

function buildStory(r: any): string {
  const nc = r.nearest_client;
  const flex = r.flex?.prediction ?? '—';
  const fedavg = r.fedavg?.prediction ?? '—';
  const trueLabel = r.true_label ?? '?';
  const client = nc ? `Client ${nc.id} (${nc.label})` : '—';
  const sim = nc ? Math.round(nc.sim_score * 100) : 0;

  let s = `Image #${r.image_id} · True label: ${trueLabel} · Nearest: ${client} (${sim}% embedding similarity)`;
  if (flex !== fedavg) s += ` · FLEX predicted "${flex}", FedAvg predicted "${fedavg}"`;
  if (r.cross_client_failure) s += ` ⚠ ${r.cross_client_failure}`;
  return s;
}
