import { create } from 'zustand';
import type { InferResult, ClientInfo, GalleryItem, NearestClient } from '../lib/demoApi';

// ── Types ──────────────────────────────────────────────────────────────────

export type { InferResult, ClientInfo, GalleryItem };

export interface MethodPrediction {
  prediction: string;
  confidence: number;
  top5: Array<{ class: string; prob: number }>;
}

export interface TrainingRound {
  round: number;
  flex:   { mean_acc: number; spread: number; client_acc: Record<string, number> };
  moon:   { mean_acc: number; spread: number; client_acc: Record<string, number> };
  fedavg: { mean_acc: number; spread: number; client_acc: Record<string, number> };
}

export interface TrainingLog {
  rounds: TrainingRound[];
  total_rounds: number;
  source?: string;
}

export interface DemoState {
  // ── Ecosystem ──────────────────────────────────────────────────────────
  ecosystem: Record<string, ClientInfo>;
  setEcosystem: (e: Record<string, ClientInfo>) => void;

  systemReady: boolean;
  mockMode: boolean;
  setSystemStatus: (ready: boolean, mock: boolean) => void;

  // ── Gallery (primary image source) ────────────────────────────────────
  selectedClientId: string;
  gallery: GalleryItem[];
  selectedImageId: number | null;
  setSelectedClient: (id: string) => void;
  setGallery: (items: GalleryItem[]) => void;
  setSelectedImageId: (id: number) => void;

  // ── Corruption ─────────────────────────────────────────────────────────
  corruptionType: 'none' | 'blur' | 'noise' | 'brightness' | 'compression' | 'contrast' | 'pixelate';
  corruptionSeverity: number;
  setCorruption: (type: DemoState['corruptionType'], severity: number) => void;

  // ── Inference ──────────────────────────────────────────────────────────
  inferResult: InferResult | null;
  isInferring: boolean;
  setInferResult: (r: InferResult) => void;
  setInferring: (v: boolean) => void;

  // ── Federation viz ────────────────────────────────────────────────────
  activeClient: string | null;
  setActiveClient: (id: string | null) => void;

  // ── Training replay ───────────────────────────────────────────────────
  trainingLog: TrainingLog | null;
  animationRound: number;
  isReplaying: boolean;
  setTrainingLog: (log: TrainingLog) => void;
  setAnimationRound: (r: number | ((prev: number) => number)) => void;
  setReplaying: (v: boolean) => void;

  // ── Story ─────────────────────────────────────────────────────────────
  storyText: string;
  setStoryText: (t: string) => void;
}

// ── Store ──────────────────────────────────────────────────────────────────

export const useDemoStore = create<DemoState>((set) => ({
  // Ecosystem
  ecosystem: {},
  setEcosystem: (e) => set({ ecosystem: e }),

  systemReady: false,
  mockMode: true,
  setSystemStatus: (ready, mock) => set({ systemReady: ready, mockMode: mock }),

  // Gallery
  selectedClientId: 'A',
  gallery: [],
  selectedImageId: null,
  setSelectedClient: (id) => set({ selectedClientId: id }),
  setGallery: (items) => set({ gallery: items }),
  setSelectedImageId: (id) => set({ selectedImageId: id, inferResult: null }),

  // Corruption
  corruptionType: 'none',
  corruptionSeverity: 0.5,
  setCorruption: (type, severity) => set({ corruptionType: type, corruptionSeverity: severity }),

  // Inference
  inferResult: null,
  isInferring: false,
  setInferResult: (r) => set({ inferResult: r, isInferring: false, activeClient: r.nearest_client?.id ?? null }),
  setInferring: (v) => set({ isInferring: v }),

  // Federation viz
  activeClient: null,
  setActiveClient: (id) => set({ activeClient: id }),

  // Training replay
  trainingLog: null,
  animationRound: 15,
  isReplaying: false,
  setTrainingLog: (log) => set({ trainingLog: log }),
  setAnimationRound: (r) =>
    set((state) => ({ animationRound: typeof r === 'function' ? r(state.animationRound) : r })),
  setReplaying: (v) => set({ isReplaying: v }),

  // Story
  storyText: 'Select an image from the federated ecosystem to begin.',
  setStoryText: (t) => set({ storyText: t }),
}));
