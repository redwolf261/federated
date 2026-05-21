import { create } from 'zustand';
import { immer } from 'zustand/middleware/immer';
import {
  ExperimentConfig, DEFAULT_CONFIG, ExperimentStatus, WsStatus,
  RoundSnapshot, ClientMetrics, PartitionInfo, LogEvent, WsEvent,
  ComparisonMethodResult, AggregationMode,
} from './types';

const MAX_HISTORY = 200;
const MAX_LOGS    = 300;

let _logCounter = 0;
function mkLog(level: LogEvent['level'], text: string): LogEvent {
  return { id: String(++_logCounter), ts: Date.now(), level, text };
}

export const METHOD_META: Record<AggregationMode, { label: string; color: string }> = {
  prototype: { label: 'FLEX',   color: '#3b9eff' },
  fedavg:    { label: 'FedAvg', color: '#ff8c42' },
  moon:      { label: 'MOON',   color: '#22d39a' },
  fedprox:   { label: 'FedProx',color: '#a78bfa' },
};

// ── Store interface ──────────────────────────────────────
interface ObservatoryStore {
  wsStatus:     WsStatus;
  config:       ExperimentConfig;
  status:       ExperimentStatus;
  currentRound: number;
  totalRounds:  number;
  history:      RoundSnapshot[];
  clientMetrics:      Record<string, ClientMetrics>;
  similarityMatrix:   number[][];
  clusterAssignments: number[];
  partition:          Record<string, PartitionInfo>;
  finalReport:        Record<string, unknown> | null;
  events:             LogEvent[];

  // Comparison mode
  comparisonActive:  boolean;
  comparisonResults: ComparisonMethodResult[];
  comparisonPhase:   AggregationMode | null;   // which method is currently running

  // Actions
  setWsStatus:       (s: WsStatus) => void;
  setConfig:         (c: Partial<ExperimentConfig>) => void;
  handleWsEvent:     (evt: WsEvent) => void;
  clearHistory:      () => void;
  setComparisonActive: (v: boolean) => void;
}

function makeComparisonResult(method: AggregationMode): ComparisonMethodResult {
  return {
    method,
    label:          METHOD_META[method].label,
    color:          METHOD_META[method].color,
    rounds:         [],
    status:         'pending',
    finalMeanAcc:   0,
    finalWorstAcc:  0,
  };
}

export const useStore = create<ObservatoryStore>()(
  immer((set) => ({
    wsStatus:     'disconnected',
    config:       DEFAULT_CONFIG,
    status:       'idle',
    currentRound: 0,
    totalRounds:  0,
    history:      [],
    clientMetrics:      {},
    similarityMatrix:   [],
    clusterAssignments: [],
    partition:          {},
    finalReport:        null,
    events:             [mkLog('info', 'Observatory ready. Configure and launch an experiment.')],
    comparisonActive:   false,
    comparisonResults:  [],
    comparisonPhase:    null,

    setWsStatus: (s) => set((state) => { state.wsStatus = s; }),

    setConfig: (c) => set((state) => { Object.assign(state.config, c); }),

    setComparisonActive: (v) => set((state) => {
      state.comparisonActive = v;
      if (v) {
        state.comparisonResults = (['prototype', 'fedavg', 'moon'] as AggregationMode[]).map(makeComparisonResult);
        state.comparisonPhase = null;
      }
    }),

    clearHistory: () => set((state) => {
      state.history           = [];
      state.currentRound      = 0;
      state.status            = 'idle';
      state.clientMetrics     = {};
      state.similarityMatrix  = [];
      state.clusterAssignments= [];
      state.finalReport       = null;
      state.comparisonActive  = false;
      state.comparisonResults = [];
      state.comparisonPhase   = null;
      state.events            = [mkLog('info', 'State cleared.')];
    }),

    handleWsEvent: (evt) => set((state) => {
      const log = (level: LogEvent['level'], text: string) => {
        state.events.unshift(mkLog(level, text));
        if (state.events.length > MAX_LOGS) state.events.length = MAX_LOGS;
      };

      switch (evt.type) {
        case 'connected':
          log('success', `WS connected (id=${evt.client_id})`);
          break;

        case 'experiment_init':
          state.status      = 'starting';
          state.totalRounds = evt.total_rounds;
          state.currentRound= 0;
          state.history     = [];
          state.clientMetrics = {};
          state.finalReport = null;
          log('info', `Experiment starting — ${evt.total_rounds} rounds, mode=${(evt.config as any).aggregation_mode}`);
          break;

        case 'partition_ready':
          state.partition = evt.partition;
          log('info', `Partition ready — ${Object.keys(evt.partition).length} clients`);
          break;

        case 'round_start':
          state.status       = 'running';
          state.currentRound = evt.round;
          log('info', `▶ Round ${evt.round}/${evt.total}`);
          break;

        case 'round_metrics': {
          const snap = evt as unknown as RoundSnapshot;
          state.history.push(snap);
          if (state.history.length > MAX_HISTORY) state.history.shift();
          for (const [cid, acc] of Object.entries(snap.client_accuracies)) {
            state.clientMetrics[cid] = {
              accuracy:   acc,
              loss:       snap.client_losses[cid] ?? 0,
              cluster_id: snap.cluster_assignments[Number(cid)] ?? undefined,
              agg_damage: snap.aggregation_damage?.[cid] ?? undefined,
            };
          }
          state.similarityMatrix   = snap.similarity_matrix   ?? [];
          state.clusterAssignments = snap.cluster_assignments ?? [];
          log(snap.mean_acc > 0.6 ? 'success' : 'warn',
            `Round ${snap.round}: mean=${(snap.mean_acc * 100).toFixed(1)}%  worst=${(snap.worst_acc * 100).toFixed(1)}%`);
          break;
        }

        case 'experiment_done':
          state.status      = 'done';
          state.finalReport = evt.report;
          log('success', '✓ Experiment complete');
          break;

        case 'experiment_stopped':
          state.status = 'idle';
          log('warn', 'Experiment stopped by user');
          break;

        case 'experiment_reset':
          state.status       = 'idle';
          state.currentRound = 0;
          state.history      = [];
          log('info', 'State reset');
          break;

        case 'error':
          state.status = 'error';
          log('error', `Error: ${evt.message}`);
          break;

        // ── Comparison events ──────────────────────────────
        case 'comparison_start':
          state.comparisonActive  = true;
          state.comparisonResults = evt.methods.map(makeComparisonResult);
          state.comparisonPhase   = null;
          state.status = 'running';
          log('info', `⚡ Comparison started — ${evt.methods.length} methods × ${evt.total_rounds} rounds`);
          break;

        case 'comparison_round': {
          state.comparisonPhase = evt.method;
          const res = state.comparisonResults.find(r => r.method === evt.method);
          if (res) {
            res.status = 'running';
            res.rounds.push({ method: evt.method, round: evt.round, total: evt.total, mean_acc: evt.mean_acc, worst_acc: evt.worst_acc });
          }
          if (evt.round === 1) log('info', `▶ Running ${METHOD_META[evt.method]?.label} …`);
          break;
        }

        case 'comparison_method_done': {
          const res = state.comparisonResults.find(r => r.method === evt.method);
          if (res) {
            res.status        = 'done';
            res.finalMeanAcc  = evt.final_mean_acc;
            res.finalWorstAcc = evt.final_worst_acc;
          }
          log('success', `✓ ${METHOD_META[evt.method]?.label} done — mean=${(evt.final_mean_acc * 100).toFixed(1)}%`);
          break;
        }

        case 'comparison_done':
          state.status        = 'done';
          state.comparisonPhase = null;
          log('success', '🏁 Comparison complete');
          break;

        case 'comparison_error': {
          const res = state.comparisonResults.find(r => r.method === evt.method);
          if (res) { res.status = 'error'; res.error = evt.message; }
          log('error', `${METHOD_META[evt.method]?.label} error: ${evt.message}`);
          break;
        }
      }
    }),
  }))
);
