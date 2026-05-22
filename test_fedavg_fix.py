"""Quick test: FedAvg with reasonable settings should get >20% on FEMNIST."""
import sys
sys.path.insert(0, '.')
from flex_persona.config.experiment_config import ExperimentConfig
from flex_persona.federated.simulator import FederatedSimulator
from flex_persona.utils.seed import set_global_seed
from pathlib import Path

print("Testing FedAvg with reasonable settings (alpha=0.5, 5 clients, 512 samples, 3 epochs)...")
for mode in ['fedavg', 'moon']:
    cfg = ExperimentConfig(
        dataset_name='femnist', num_clients=5, random_seed=42,
        partition_mode='dirichlet', dirichlet_alpha=0.5,   # less extreme
    )
    cfg.training.rounds = 5
    cfg.training.local_epochs = 5           # more local epochs
    cfg.training.batch_size = 64
    cfg.training.learning_rate = 0.005     # lower LR
    cfg.training.weight_decay = 1e-4
    cfg.training.aggregation_mode = mode
    cfg.training.max_samples_per_client = 512   # more data
    cfg.model.num_classes = 62
    cfg.model.client_backbones = ['small_cnn'] * 5
    cfg.clustering.num_clusters = 3
    set_global_seed(42)
    sim = FederatedSimulator(workspace_root=Path('.'), config=cfg)
    accs = []
    for r in range(1, 6):
        state = sim.run_round(r)
        ev = state.metadata.get('evaluation', {})
        acc = ev.get('mean_client_accuracy', 0.0)
        accs.append(acc)
        print(f"  [{mode}] Round {r}: mean={acc*100:.1f}%  worst={ev.get('worst_client_accuracy',0)*100:.1f}%")
    print(f"  [{mode}] Final: {accs[-1]*100:.1f}% (was {accs[0]*100:.1f}% at round 1)")
    print()
