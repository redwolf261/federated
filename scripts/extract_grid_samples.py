import os
import json
import random
from pathlib import Path

# Fix the DeprecationWarning
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*align should be passed.*")

import numpy as np
import torchvision
from PIL import Image

WORKSPACE = Path(__file__).resolve().parent.parent
GRID_DIR = WORKSPACE / "demo" / "samples" / "grids"
GRID_DIR.mkdir(parents=True, exist_ok=True)

try:
    ds = torchvision.datasets.CIFAR10(root=str(WORKSPACE / 'data'), train=True, download=True)
except Exception as e:
    print(f"Failed to load CIFAR10: {e}")
    exit(1)

CIFAR_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Group indices by class
class_indices = {i: [] for i in range(10)}
for idx, (_, target) in enumerate(ds):
    class_indices[target].append(idx)
    if all(len(v) > 20 for v in class_indices.values()):
        break # We have enough

PROFILES = {
    'A': ['cat', 'dog', 'deer', 'horse'],
    'B': ['truck', 'automobile', 'ship', 'airplane'],
    'C': ['cat', 'truck', 'ship', 'bird', 'frog', 'deer'], # noisy data
    'D': ['dog', 'automobile', 'bird', 'frog'],
    'E': ['bird', 'ship', 'frog', 'airplane'], # unseen
}

client_images = {}

for client_id, classes in PROFILES.items():
    images = []
    # Pick 9 random images (3x3 grid) for this client
    for _ in range(9):
        c_name = random.choice(classes)
        c_idx = CIFAR_CLASSES.index(c_name)
        img_idx = random.choice(class_indices[c_idx])
        img, _ = ds[img_idx]
        
        # Apply corruption if needed
        if client_id == 'C': # Noise
            arr = np.array(img).astype(np.float32)
            noise = np.random.normal(0, 40, arr.shape)
            img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
        elif client_id == 'D': # Brightness
            arr = np.array(img).astype(np.float32)
            img = Image.fromarray(np.clip(arr * 1.5, 0, 255).astype(np.uint8))
            
        out_name = f"{client_id}_{len(images)}.png"
        img.save(GRID_DIR / out_name)
        images.append(out_name)
    
    client_images[client_id] = images

# Save the manifest
with open(GRID_DIR / "manifest.json", "w") as f:
    json.dump(client_images, f)

print("Generated grid images and manifest.")
