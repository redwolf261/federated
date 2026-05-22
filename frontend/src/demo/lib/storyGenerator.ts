import type { MatchResult, MethodPrediction } from '../store/useDemoStore';

const CLIENT_LABELS: Record<string, string> = {
  A: 'Client A (Animals)',
  B: 'Client B (Vehicles)',
  C: 'Client C (Noisy Data)',
  D: 'Client D (Brightness Shift)',
  E: 'Client E (Unseen Distribution)',
};

export function generateStory(
  predictions: Record<string, Pick<MethodPrediction, 'prediction' | 'confidence'>> | null,
  matchResult: MatchResult | null
): string {
  if (!predictions || !matchResult) {
    return 'Upload an image or select a sample to begin the federated learning demo.';
  }

  const client = CLIENT_LABELS[matchResult.nearest_client] ?? `Client ${matchResult.nearest_client}`;
  const flexPred = predictions.flex;
  const fedavgPred = predictions.fedavg;

  let story = `This image resembles ${client}'s distribution (${Math.round(matchResult.match_confidence * 100)}% match). `;

  if (flexPred && fedavgPred) {
    if (flexPred.prediction === fedavgPred.prediction) {
      story += `Both FLEX and FedAvg agree on "${flexPred.prediction}", but FLEX shows higher confidence (${Math.round(flexPred.confidence * 100)}% vs ${Math.round(fedavgPred.confidence * 100)}%). `;
    } else {
      story += `FLEX predicts "${flexPred.prediction}" (${Math.round(flexPred.confidence * 100)}%) while FedAvg misclassifies as "${fedavgPred.prediction}" (${Math.round(fedavgPred.confidence * 100)}%). `;
    }
  }

  if (matchResult.corruption_detected) {
    story += `Detected ${matchResult.corruption_detected} corruption (${Math.round(matchResult.corruption_intensity * 100)}% intensity) — this shifts the image toward ${matchResult.contributing_clients.join(' and ')}'s regime. `;
  }

  if (matchResult.nearest_client === 'E') {
    story +=
      "This is an unseen client distribution — never encountered during training. FLEX's prototype alignment maintains robustness.";
  } else {
    story += matchResult.explanation;
  }

  return story;
}
