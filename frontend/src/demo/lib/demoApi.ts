const BASE = 'http://localhost:8000';

// ── Types ──────────────────────────────────────────────────────────────────

export interface GalleryItem {
  image_id: number;
  label: string;
}

export interface ClientInfo {
  label: string;
  description: string;
  color: string;
  primary_classes: string[];
  train_count: number;
  eval_count: number;
  class_counts: Record<string, number>;
  gallery_indices: number[];
  is_ood: boolean;
}

export interface NearestClient {
  id: string;
  label: string;
  description: string;
  color: string;
  sim_score: number;
  all_scores: Record<string, number>;
  explanation: string;
  is_ood: boolean;
}

export interface InferResult {
  flex:   { prediction: string; confidence: number; top5: Array<{ class: string; prob: number }> };
  fedavg: { prediction: string; confidence: number; top5: Array<{ class: string; prob: number }> };
  moon:   { prediction: string; confidence: number; top5: Array<{ class: string; prob: number }> };
  latency_ms: number;
  image_id: number;
  true_label: string;
  corruption: string;
  severity: number;
  nearest_client: NearestClient;
  ground_truth_client: string;
  cross_client_failure: string;
}

// ── API calls ──────────────────────────────────────────────────────────────

export async function fetchStatus(): Promise<{ ready: boolean; mock_mode: boolean; message: string }> {
  const res = await fetch(`${BASE}/api/demo/status`);
  if (!res.ok) return { ready: false, mock_mode: true, message: 'Unreachable' };
  return res.json();
}

export async function fetchEcosystem(): Promise<Record<string, ClientInfo>> {
  const res = await fetch(`${BASE}/api/demo/ecosystem`);
  if (!res.ok) return {};
  return res.json();
}

export async function fetchClientGallery(clientId: string, n = 20): Promise<GalleryItem[]> {
  const res = await fetch(`${BASE}/api/demo/client/${clientId}/gallery?n=${n}`);
  if (!res.ok) return [];
  const data = await res.json();
  return data.gallery ?? [];
}

export async function fetchRandomSample(clientId: string): Promise<{ image_id: number; label: string; client_id: string }> {
  const res = await fetch(`${BASE}/api/demo/random?client_id=${clientId}`);
  if (!res.ok) throw new Error('Random sample failed');
  return res.json();
}

export async function runInfer(
  imageId: number,
  corruption: string = 'none',
  severity: number = 0.5
): Promise<InferResult> {
  const res = await fetch(`${BASE}/api/demo/infer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_id: imageId, corruption, severity }),
  });
  if (!res.ok) throw new Error('Inference failed');
  return res.json();
}

export async function fetchStory(): Promise<Record<string, unknown>> {
  const res = await fetch(`${BASE}/api/demo/story`);
  if (!res.ok) throw new Error('Story fetch failed');
  return res.json();
}

export async function fetchAssetsManifest(): Promise<Record<string, { thumbnails: string[]; gallery_indices: number[]; class_counts: Record<string, number> }>> {
  const res = await fetch(`${BASE}/api/demo/assets/manifest`);
  if (!res.ok) return {};
  return res.json();
}

/** URL for a CIFAR-10 image served from the backend */
export function imageUrl(imageId: number, corruption = 'none', severity = 0.5, size = 128): string {
  return `${BASE}/api/demo/image/${imageId}?corruption=${corruption}&severity=${severity}&size=${size}`;
}

/** URL for a pre-generated thumbnail */
export function thumbnailUrl(filename: string): string {
  return `${BASE}/api/demo/thumbnail/${filename}`;
}
