#!/usr/bin/env python3
"""
CNN that predicts final (year 50) terrain distribution directly from initial grid.

Architecture: UNet-style with skip connections.
Input: 40x40 × C channels (terrain one-hot encoding + distance features)
Output: 40x40 × 6 (per-cell class probability distribution)
Loss: KL divergence (matching competition metric)

Training data: 12K+ replay final frames (each is one sample of the distribution).
Multiple replays per seed are aggregated into soft labels.

Usage:
  python train_cnn.py extract     # extract training data from replays → .npz
  python train_cnn.py train       # train CNN model
  python train_cnn.py predict     # predict on a grid
"""

import numpy as np
import json
import os
import sys
import time
from glob import glob
from collections import defaultdict

W, H = 40, 40
OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5
NUM_CLASSES = 6

TERRAIN_TO_CLASS = {EMPTY: 0, OCEAN: 0, PLAINS: 0,
                    SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}


def grid_to_channels(grid):
    """Convert 40x40 terrain grid to multi-channel tensor.

    Channels:
    0: is_ocean
    1: is_plains/empty
    2: is_settlement
    3: is_port
    4: is_forest
    5: is_mountain
    6: distance to nearest settlement (normalized)
    7: adjacent settlement count (normalized)
    8: adjacent forest count (normalized)
    9: is_coastal
    """
    g = np.array(grid)
    channels = np.zeros((10, H, W), dtype=np.float32)

    channels[0] = (g == OCEAN).astype(np.float32)
    channels[1] = ((g == PLAINS) | (g == EMPTY)).astype(np.float32)
    channels[2] = (g == SETTLEMENT).astype(np.float32)
    channels[3] = (g == PORT).astype(np.float32)
    channels[4] = (g == FOREST).astype(np.float32)
    channels[5] = (g == MOUNTAIN).astype(np.float32)

    # Distance to nearest settlement
    from collections import deque
    dist = np.full((H, W), 99, dtype=np.float32)
    queue = deque()
    for y in range(H):
        for x in range(W):
            if g[y, x] in (SETTLEMENT, PORT):
                dist[y, x] = 0
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and dist[ny, nx] > dist[y, x] + 1:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))
    channels[6] = dist / 20.0  # normalize

    # Adjacent settlement count
    for y in range(H):
        for x in range(W):
            count = 0
            for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and g[ny, nx] in (SETTLEMENT, PORT):
                    count += 1
            channels[7, y, x] = count / 8.0

    # Adjacent forest count
    for y in range(H):
        for x in range(W):
            count = 0
            for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and g[ny, nx] == FOREST:
                    count += 1
            channels[8, y, x] = count / 8.0

    # Is coastal
    for y in range(H):
        for x in range(W):
            for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and g[ny, nx] == OCEAN:
                    channels[9, y, x] = 1.0
                    break

    return channels


def extract_training_data(replay_dir, max_replays_per_seed=100):
    """Extract (initial_grid_channels, final_distribution) pairs from replays.

    For each round/seed, aggregates multiple replay final frames into
    a soft probability distribution (ground truth).
    """
    inputs = []   # list of (10, 40, 40) channel tensors
    targets = []  # list of (40, 40, 6) probability distributions

    for rd in sorted(glob(os.path.join(replay_dir, "*"))):
        if not os.path.isdir(rd):
            continue
        for sd in sorted(glob(os.path.join(rd, "seed_*"))):
            files = sorted(glob(os.path.join(sd, "replay_*.json")))[:max_replays_per_seed]
            if len(files) < 5:
                continue  # need enough for distribution

            # Load initial grid from first replay
            try:
                with open(files[0]) as f:
                    first = json.load(f)
                ig = first["frames"][0]["grid"]
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            channels = grid_to_channels(ig)

            # Aggregate final frames into distribution
            counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float32)
            n_good = 0
            for fp in files:
                try:
                    with open(fp) as f:
                        replay = json.load(f)
                    final = replay["frames"][-1]["grid"]
                    for y in range(H):
                        for x in range(W):
                            cls = TERRAIN_TO_CLASS.get(final[y][x], 0)
                            counts[y, x, cls] += 1
                    n_good += 1
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue
            if n_good < 5:
                continue

            dist = counts / n_good
            dist = np.maximum(dist, 0.005)
            dist /= dist.sum(axis=-1, keepdims=True)

            inputs.append(channels)
            targets.append(dist)

    print(f"Extracted {len(inputs)} training samples from replay data")
    return np.array(inputs), np.array(targets)


def augment_data(inputs, targets):
    """8x data augmentation via rotations and reflections."""
    aug_inputs = [inputs]
    aug_targets = [targets]

    for k in [1, 2, 3]:  # 90°, 180°, 270° rotations
        aug_inputs.append(np.rot90(inputs, k, axes=(2, 3)))
        aug_targets.append(np.rot90(targets, k, axes=(1, 2)))

    # Horizontal flip
    flipped_i = inputs[:, :, :, ::-1].copy()
    flipped_t = targets[:, :, ::-1, :].copy()
    aug_inputs.append(flipped_i)
    aug_targets.append(flipped_t)

    for k in [1, 2, 3]:
        aug_inputs.append(np.rot90(flipped_i, k, axes=(2, 3)))
        aug_targets.append(np.rot90(flipped_t, k, axes=(1, 2)))

    return np.concatenate(aug_inputs), np.concatenate(aug_targets)


# ── Model definition (PyTorch) ──────────────────────────────────────────────

def build_model():
    import torch
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
        def forward(self, x):
            return self.conv(x)

    class UNet(nn.Module):
        def __init__(self, in_channels=10, out_channels=6):
            super().__init__()
            # Encoder
            self.enc1 = ConvBlock(in_channels, 64)
            self.enc2 = ConvBlock(64, 128)
            self.enc3 = ConvBlock(128, 256)

            # Bottleneck
            self.bottleneck = ConvBlock(256, 512)

            # Decoder
            self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
            self.dec3 = ConvBlock(512, 256)
            self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec2 = ConvBlock(256, 128)
            self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec1 = ConvBlock(128, 64)

            # Output
            self.out_conv = nn.Conv2d(64, out_channels, 1)
            self.pool = nn.MaxPool2d(2)

        def forward(self, x):
            # Pad to 48x48 (divisible by 8)
            x = nn.functional.pad(x, (4, 4, 4, 4), mode='reflect')

            e1 = self.enc1(x)       # 48x48
            e2 = self.enc2(self.pool(e1))  # 24x24
            e3 = self.enc3(self.pool(e2))  # 12x12
            b = self.bottleneck(self.pool(e3))  # 6x6

            d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

            out = self.out_conv(d1)
            # Crop back to 40x40
            out = out[:, :, 4:44, 4:44]
            # Softmax over classes
            out = torch.softmax(out, dim=1)
            return out

    return UNet()


def train_model(inputs, targets, n_epochs=200, lr=0.001, batch_size=16):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)

    # Convert to tensors
    X = torch.FloatTensor(inputs).to(device)
    # Targets: (N, H, W, 6) → (N, 6, H, W) for loss computation
    Y = torch.FloatTensor(targets).permute(0, 3, 1, 2).to(device)

    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # KL divergence loss (matching competition metric)
    def kl_loss(pred, target):
        # pred and target are (B, 6, H, W)
        pred = torch.clamp(pred, min=1e-6)
        target = torch.clamp(target, min=1e-6)
        # Entropy weighting
        entropy = -torch.sum(target * torch.log(target), dim=1)  # (B, H, W)
        kl = torch.sum(target * torch.log(target / pred), dim=1)  # (B, H, W)
        # Weight by entropy (only score dynamic cells)
        mask = entropy > 0.01
        if mask.sum() == 0:
            return torch.tensor(0.0, device=device)
        weighted_kl = (kl * entropy * mask.float()).sum() / (entropy * mask.float()).sum()
        return weighted_kl

    best_loss = float("inf")
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_Y in loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = kl_loss(pred, batch_Y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)

        if epoch % 20 == 0 or avg_loss < best_loss:
            # Compute competition score
            model.eval()
            with torch.no_grad():
                all_pred = model(X).cpu().numpy()
            all_pred = np.transpose(all_pred, (0, 2, 3, 1))  # (N, H, W, 6)
            scores = []
            tgt_np = targets
            for i in range(len(tgt_np)):
                p = np.maximum(tgt_np[i], 1e-10)
                q = np.maximum(all_pred[i], 1e-10)
                kl = np.sum(p * np.log(p / q), axis=-1)
                ent = -np.sum(p * np.log(p), axis=-1)
                m = ent > 0.01
                if m.sum() == 0:
                    scores.append(100.0)
                else:
                    wkl = np.average(kl[m], weights=ent[m])
                    scores.append(max(0, min(100, 100 * np.exp(-3 * wkl))))
            mean_score = np.mean(scores)

            marker = " ***" if avg_loss < best_loss else ""
            print(f"  Epoch {epoch:4d}: loss={avg_loss:.6f}  "
                  f"score={mean_score:.1f}  lr={scheduler.get_last_lr()[0]:.6f}{marker}")

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), "data/cnn_model.pt")

    return model


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    replay_dir = (os.path.expanduser("~/replays")
                  if os.path.exists(os.path.expanduser("~/replays"))
                  else "data/replays")

    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"

    if cmd in ("extract", "all"):
        print("Extracting training data from replays...")
        inputs, targets = extract_training_data(replay_dir, max_replays_per_seed=100)
        print(f"Raw: {len(inputs)} samples")
        inputs, targets = augment_data(inputs, targets)
        print(f"Augmented: {len(inputs)} samples")
        os.makedirs("data", exist_ok=True)
        np.savez_compressed("data/cnn_training_data.npz",
                            inputs=inputs, targets=targets)
        print("Saved to data/cnn_training_data.npz")

    if cmd in ("train", "all"):
        if cmd == "train":
            print("Loading training data...")
            data = np.load("data/cnn_training_data.npz")
            inputs, targets = data["inputs"], data["targets"]
        print(f"Training CNN on {len(inputs)} samples...")
        model = train_model(inputs, targets, n_epochs=300, lr=0.001)
        print("Training complete. Model saved to data/cnn_model.pt")
