// ── All TypeScript interfaces for the FL Observatory ──

export type WsStatus = 'disconnected' | 'connecting' | 'connected' | 'error';
export type ExperimentStatus = 'idle' | 'starting' | 'running' | 'done' | 'error';
export type AggregationMode = 'prototype' | 'fedavg' | 'fedprox' | 'moon';
export type PartitionMode = 'dirichlet' | 'natural' | 'iid';
export type ComparisonStatus = 'idle' | 'running' | 'done';

// ── Config ──────────────────────────────────────────────
export interface ExperimentConfig {
  experiment_name: string;
  dataset_name: 'femnist' | 'cifar10' | 'cifar100';
  num_clients: number;
  dirichlet_alpha: number;
  partition_mode: PartitionMode;
  random_seed: number;
  rounds: number;
  local_epochs: number;
  cluster_aware_epochs: number;
  batch_size: number;
  learning_rate: number;
  weight_decay: number;
  lambda_cluster: number;
  aggregation_mode: AggregationMode;
  max_samples_per_client: number;
  num_clusters: number;
}

export const DEFAULT_CONFIG: ExperimentConfig = {
  experiment_name: 'observatory_run',
  dataset_name: 'femnist',
  num_clients: 6,
  dirichlet_alpha: 0.1,
  partition_mode: 'dirichlet',
  random_seed: 42,
  rounds: 15,
  local_epochs: 3,
  cluster_aware_epochs: 2,
  batch_size: 64,
  learning_rate: 0.01,
  weight_decay: 1e-5,
  lambda_cluster: 0.1,
  aggregation_mode: 'prototype',
  max_samples_per_client: 256,
  num_clusters: 3,
};

// ── Metrics ─────────────────────────────────────────────
export interface ClientMetrics {
  accuracy: number;
  loss: number;
  cluster_id?: number;
  agg_damage?: number;
}

export interface RoundSnapshot {
  round: number;
  total: number;
  mean_acc: number;
  worst_acc: number;
  p10_acc: number;
  client_accuracies: Record<string, number>;
  client_losses: Record<string, number>;
  similarity_matrix: number[][];
  cluster_assignments: number[];
  aggregation_damage: Record<string, number>;
  communication: { c2s_bytes: number; s2c_bytes: number };
}

export interface PartitionInfo {
  num_samples: number;
  class_distribution: Record<string, number>;
}

// ── Comparison ───────────────────────────────────────────
export interface ComparisonRound {
  method: AggregationMode;
  round: number;
  total: number;
  mean_acc: number;
  worst_acc: number;
}

export interface ComparisonMethodResult {
  method: AggregationMode;
  label: string;
  color: string;
  rounds: ComparisonRound[];
  status: 'pending' | 'running' | 'done' | 'error';
  finalMeanAcc: number;
  finalWorstAcc: number;
  error?: string;
}

// ── WebSocket Events ─────────────────────────────────────
export type WsEvent =
  | { type: 'connected'; client_id: string; current_state: { status: string; current_round: number; total_rounds: number } }
  | { type: 'experiment_init'; config: ExperimentConfig; total_rounds: number }
  | { type: 'partition_ready'; partition: Record<string, PartitionInfo> }
  | { type: 'round_start'; round: number; total: number }
  | { type: 'round_metrics' } & RoundSnapshot
  | { type: 'experiment_done'; report: Record<string, unknown> }
  | { type: 'experiment_stopped' }
  | { type: 'experiment_reset' }
  | { type: 'error'; message: string }
  | { type: 'comparison_start'; methods: AggregationMode[]; total_rounds: number }
  | { type: 'comparison_round'; method: AggregationMode; round: number; total: number; mean_acc: number; worst_acc: number }
  | { type: 'comparison_method_done'; method: AggregationMode; final_mean_acc: number; final_worst_acc: number }
  | { type: 'comparison_done'; summary: Record<string, unknown> }
  | { type: 'comparison_error'; method: AggregationMode; message: string };

// ── Log ──────────────────────────────────────────────────
export interface LogEvent {
  id: string;
  ts: number;
  level: 'info' | 'success' | 'warn' | 'error';
  text: string;
}
