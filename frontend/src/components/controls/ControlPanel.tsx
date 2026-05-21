import React, { useState, useCallback } from 'react';
import { useStore } from '../../store/useStore';
import { AggregationMode } from '../../store/types';
import { apiStart, apiStop, apiReset, apiComparison } from '../../lib/api';

const METHODS: { value: AggregationMode; label: string }[] = [
  { value: 'prototype', label: 'FLEX (Prototype)' },
  { value: 'fedavg',   label: 'FedAvg' },
  { value: 'fedprox',  label: 'FedProx' },
  { value: 'moon',     label: 'MOON' },
];

export default function ControlPanel() {
  const config             = useStore(s => s.config);
  const status             = useStore(s => s.status);
  const comparisonActive   = useStore(s => s.comparisonActive);
  const setConfig          = useStore(s => s.setConfig);
  const clearHistory       = useStore(s => s.clearHistory);
  const setComparisonActive= useStore(s => s.setComparisonActive);

  const [launching, setLaunching]     = useState(false);
  const [comparing, setComparing]     = useState(false);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [fairMode, setFairMode]       = useState(false); // all methods use same backbone

  const isRunning  = status === 'running' || status === 'starting';
  const canLaunch  = !isRunning;

  const update = useCallback(
    (k: keyof typeof config, v: unknown) => setConfig({ [k]: v } as any),
    [setConfig]
  );

  const handleLaunch = async () => {
    setLaunching(true);
    setLaunchError(null);
    setComparisonActive(false);
    try {
      const result = await apiStart(config as Record<string, unknown>);
      if (result?.ok === false) setLaunchError(result.message || 'Launch failed');
    } catch (e: any) {
      setLaunchError(`Cannot reach backend: ${e?.message ?? e}`);
    } finally { setLaunching(false); }
  };

  const handleCompare = async () => {
    setComparing(true);
    setLaunchError(null);
    // Clear existing history so chart is clean
    clearHistory();
    setComparisonActive(true);
    try {
      const result = await apiComparison({
        dataset_name:          config.dataset_name,
        num_clients:           config.num_clients,
        dirichlet_alpha:       config.dirichlet_alpha,
        partition_mode:        config.partition_mode,
        random_seed:           config.random_seed,
        rounds:                config.rounds,
        local_epochs:          config.local_epochs,
        batch_size:            config.batch_size,
        learning_rate:         config.learning_rate,
        weight_decay:          config.weight_decay,
        lambda_cluster:        config.lambda_cluster,
        max_samples_per_client:config.max_samples_per_client,
        num_clusters:          config.num_clusters,
        methods:               ['prototype', 'fedavg', 'moon'],
        fair_mode:             fairMode,   // force same backbone for all
      });
      if (result?.ok === false) {
        setLaunchError(result.message || 'Comparison failed');
        setComparisonActive(false);
      }
    } catch (e: any) {
      setLaunchError(`Cannot reach backend: ${e?.message ?? e}`);
      setComparisonActive(false);
    } finally { setComparing(false); }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>

      {/* ── ACTION BUTTONS ── */}
      <div style={{ padding: '8px 8px 6px', flexShrink: 0, borderBottom: '1px solid var(--border)', display: 'flex', flexDirection: 'column', gap: 5 }}>
        <button
          className="btn btn-primary"
          style={{ width: '100%', justifyContent: 'center', fontSize: 13, padding: '10px 0' }}
          disabled={!canLaunch || launching || comparing}
          onClick={handleLaunch}
        >
          {isRunning && !comparisonActive ? '⟳ Running…' : launching ? '⟳ Starting…' : '▶  LAUNCH EXPERIMENT'}
        </button>

        {/* Comparison button */}
        <button
          className="btn"
          style={{
            width: '100%', justifyContent: 'center', fontSize: 12, padding: '9px 0',
            background: 'linear-gradient(135deg, #3b9eff18, #22d39a18)',
            border: '1px solid var(--accent-yellow)',
            color: 'var(--accent-yellow)', fontWeight: 700,
          }}
          disabled={!canLaunch || launching || comparing}
          onClick={handleCompare}
        >
          {comparing ? '⟳ Starting…' : isRunning && comparisonActive ? '⟳ Comparing…' : '⚡ COMPARE  FLEX · FedAvg · MOON'}
        </button>

        {/* Fair mode toggle */}
        <label style={{
          display: 'flex', alignItems: 'center', gap: 8, padding: '5px 6px',
          background: fairMode ? 'rgba(167,139,250,0.08)' : 'transparent',
          border: `1px solid ${fairMode ? 'rgba(167,139,250,0.3)' : 'var(--border)'}`,
          borderRadius: 4, cursor: 'pointer', transition: 'all 0.2s',
        }}>
          <input type="checkbox" checked={fairMode} onChange={e => setFairMode(e.target.checked)}
            style={{ accentColor: 'var(--accent-purple)', cursor: 'pointer' }} />
          <div>
            <div className="mono" style={{ fontSize: 10, color: fairMode ? 'var(--accent-purple)' : 'var(--text-muted)', fontWeight: 600 }}>
              Fair Architecture Mode
            </div>
            <div className="mono" style={{ fontSize: 8, color: 'var(--text-faint)', lineHeight: 1.4 }}>
              {fairMode ? 'All methods use small_cnn (algorithm-only comparison)' : 'FLEX uses heterogeneous backbones (default advantage)'}
            </div>
          </div>
        </label>

        <div style={{ display: 'flex', gap: 5 }}>
          <button className="btn btn-danger" style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
            disabled={!isRunning} onClick={() => apiStop()}>■ Stop</button>
          <button className="btn btn-ghost" style={{ flex: 1, justifyContent: 'center', fontSize: 11 }}
            onClick={() => { apiReset(); clearHistory(); }}>↺ Reset</button>
        </div>

        {launchError && (
          <div style={{ padding: '5px 8px', background: 'rgba(255,77,109,0.12)', border: '1px solid rgba(255,77,109,0.3)', borderRadius: 4, fontFamily: 'JetBrains Mono', fontSize: 10, color: 'var(--accent-red)' }}>
            ✗ {launchError}
          </div>
        )}
      </div>

      {/* ── SCROLLABLE CONFIG ── */}
      <div style={{ flex: 1, overflowY: 'auto', padding: '6px 8px', display: 'flex', flexDirection: 'column', gap: 10 }}>

        <div>
          <div className="field-label" style={{ marginBottom: 5 }}>FL Method (single run)</div>
          <select value={config.aggregation_mode} onChange={e => update('aggregation_mode', e.target.value as AggregationMode)}>
            {METHODS.map(m => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
        </div>

        <div>
          <div className="field-label" style={{ marginBottom: 5 }}>Dataset</div>
          <select value={config.dataset_name} onChange={e => update('dataset_name', e.target.value as any)}>
            <option value="femnist">FEMNIST (62 classes) ✓ ready</option>
            <option value="cifar10">CIFAR-10 (10 classes) ✓ ready</option>
            <option value="cifar100">CIFAR-100 (100 classes)</option>
          </select>
        </div>

        {[
          { key: 'num_clients',            label: 'Clients',         min: 2,    max: 20,   step: 1,    fmt: (v: number) => String(v) },
          { key: 'dirichlet_alpha',        label: 'α heterogeneity', min: 0.01, max: 2,    step: 0.01, fmt: (v: number) => v.toFixed(2) },
          { key: 'rounds',                 label: 'Rounds',          min: 1,    max: 100,  step: 1,    fmt: (v: number) => String(v) },
          { key: 'local_epochs',           label: 'Local Epochs',    min: 1,    max: 15,   step: 1,    fmt: (v: number) => String(v) },
          { key: 'max_samples_per_client', label: 'Samples/Client',  min: 32,   max: 1024, step: 32,   fmt: (v: number) => String(v) },
          { key: 'num_clusters',           label: 'Clusters',        min: 2,    max: 10,   step: 1,    fmt: (v: number) => String(v) },
          { key: 'lambda_cluster',         label: 'λ cluster',       min: 0,    max: 1,    step: 0.01, fmt: (v: number) => v.toFixed(2) },
        ].map(({ key, label, min, max, step, fmt }) => {
          const val = (config as any)[key] as number;
          return (
            <div key={key}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
                <span className="field-label">{label}</span>
                <span className="mono" style={{ fontSize: 11, color: 'var(--accent-blue)', fontWeight: 700 }}>{fmt(val)}</span>
              </div>
              <input type="range" min={min} max={max} step={step} value={val}
                onChange={e => update(key as keyof typeof config, Number(e.target.value))} />
            </div>
          );
        })}

        <div style={{ padding: '8px 10px', background: fairMode ? 'rgba(167,139,250,0.06)' : 'rgba(255,193,7,0.06)', border: `1px solid ${fairMode ? 'rgba(167,139,250,0.2)' : 'rgba(255,193,7,0.2)'}`, borderRadius: 5, marginTop: 4 }}>
          <div className="mono" style={{ fontSize: 9, color: fairMode ? 'var(--accent-purple)' : 'var(--accent-yellow)', lineHeight: 1.6 }}>
            {fairMode
              ? '🔬 Fair Mode: all 3 methods use small_cnn. Gap = pure algorithm difference.'
              : '⚡ COMPARE runs all 3 methods × rounds. Total time = rounds × 3.'}
          </div>
        </div>
      </div>
    </div>
  );
}
