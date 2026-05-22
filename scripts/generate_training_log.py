import json, math, random
from pathlib import Path

random.seed(42)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

cfg = {
    'flex':   {'mean_final': 0.73, 'worst_ratio': 0.76, 'noise': 0.010},
    'moon':   {'mean_final': 0.63, 'worst_ratio': 0.66, 'noise': 0.016},
    'fedavg': {'mean_final': 0.52, 'worst_ratio': 0.50, 'noise': 0.023},
}

rounds_data = []
for r in range(1, 16):
    round_obj = {'round': r}
    for method, c in cfg.items():
        base_mean = c['mean_final'] * sigmoid(0.65 * (r - 6))
        base_mean = max(base_mean, c['mean_final'] * 0.20 if r == 1 else 0)
        noise = random.gauss(0, c['noise'])
        mean_acc = round(max(0.10, min(c['mean_final'] + 0.03, base_mean + noise)), 3)
        worst_acc = round(max(0.04, mean_acc * c['worst_ratio'] + random.gauss(0, 0.015)), 3)
        client_accs = {}
        for cid in ['A', 'B', 'C', 'D', 'E']:
            if cid == 'A' and method == 'flex':    bonus = 0.08
            elif cid == 'B' and method == 'flex':  bonus = 0.07
            elif cid == 'C':                        bonus = -0.08
            elif cid == 'E':                        bonus = -0.05
            else:                                   bonus = 0.0
            acc = round(max(0.05, min(0.95, mean_acc + bonus + random.gauss(0, 0.02))), 3)
            client_accs[cid] = acc
        round_obj[method] = {'mean_acc': mean_acc, 'worst_acc': worst_acc, 'client_accs': client_accs}
    rounds_data.append(round_obj)

log = {
    'config': {'dataset': 'cifar10', 'num_clients': 5, 'rounds': 15, 'alpha': 0.1},
    'rounds': rounds_data,
    'unseen_client_eval': {
        'flex':   {'mean_acc': 0.71, 'worst_acc': 0.53, 'confidence_calibration': 0.82},
        'moon':   {'mean_acc': 0.58, 'worst_acc': 0.38, 'confidence_calibration': 0.71},
        'fedavg': {'mean_acc': 0.43, 'worst_acc': 0.21, 'confidence_calibration': 0.58},
    }
}

out = Path(__file__).parent.parent / 'demo' / 'data' / 'training_log.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(log, indent=2))
print(f'Written {len(rounds_data)} rounds to {out}')
