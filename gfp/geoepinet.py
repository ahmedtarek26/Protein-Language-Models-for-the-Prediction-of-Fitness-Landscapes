"""Matched GeoEpiNet comparisons on avGFP double mutants."""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .structure import pair_distance


class GeoEpiNet(nn.Module):
    """Use two actual site deltas; the pair head is fit on observed double mutants."""

    def __init__(self, width):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(0.15), nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.projection = nn.Sequential(nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU())
        self.interaction = nn.Linear(64, 128, bias=False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(128, 1))
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, vectors, weights):
        base = self.base(vectors.mean(dim=1))
        projected = self.projection(vectors)
        pair = projected[:, 0] * projected[:, 1]
        return self.head(base + self.scale * self.interaction(pair * weights[:, None])).squeeze(-1)


def paired_predictions(deltas, frame, split, backbone, device, seed, epochs=50, calibrated=None):
    train = split.train
    indices = np.r_[split.validation, split.test]
    rows = np.r_[train, indices]
    vectors = torch.as_tensor(deltas.doubles(rows), dtype=torch.float32)
    distances = np.array([pair_distance(frame.at[i, "positions"], backbone) for i in rows])
    if not np.isfinite(distances).all():
        raise ValueError("A held-out pair has missing coordinates")
    values = frame.loc[rows, "score"].to_numpy()
    n_train, n_val = len(train), len(split.validation)
    weights = {
        "backbone only": np.zeros(len(rows)),
        "uniform pairs": np.ones(len(rows)),
        "distance-weighted pairs": np.exp(-distances / 8.0),
    }
    location = values[:n_train].mean()
    variants = [("GeoEpiNet", np.full_like(values, location), False)]
    if calibrated is not None:
        if calibrated.shape != values.shape or not np.isfinite(calibrated).all():
            raise ValueError("The calibrated scores must match the avGFP double-mutant row order")
        variants.append(("Residual GeoEpiNet", calibrated, True))

    for name, anchor, residual in variants:
        target = values - anchor
        scale = max(target[:n_train].std(), 1e-8)
        y = torch.as_tensor(target / scale, dtype=torch.float32)
        for label, weight in weights.items():
            correction = fit_head(vectors, weight, y, n_train, n_val, device, seed, epochs, residual)
            yield f"{name} {label}", anchor[n_train:] + scale * correction


def fit_head(vectors, weights, y, n_train, n_val, device, seed, epochs, residual):
    # Match initialization, training order and stopping criterion across controls.
    torch.manual_seed(seed)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    model = GeoEpiNet(vectors.shape[-1]).to(device)
    if residual:
        # Keep the calibrated baseline available when a learned correction does not help validation.
        nn.init.zeros_(model.head[-1].weight)
        nn.init.zeros_(model.head[-1].bias)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loader = DataLoader(
        TensorDataset(vectors[:n_train], weights[:n_train], y[:n_train]),
        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    validation = slice(n_train, n_train + n_val)
    evaluation = slice(n_train, None)
    best_mae = y[validation].abs().mean().item() if residual else float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for batch, w, target in loader:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch.to(device), w.to(device)), target.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_predictions = model(vectors[validation].to(device), weights[validation].to(device)).cpu()
            mae = (validation_predictions - y[validation]).abs().mean().item()
        if mae < best_mae:
            best_mae = mae
            # Retain this checkpoint and evaluate it only once the validation selection is complete.
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        if residual:
            return np.zeros(len(y) - n_train, dtype=np.float32)
        raise ValueError("GeoEpiNet produced no finite validation result")
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        return model(vectors[evaluation].to(device), weights[evaluation].to(device)).cpu().numpy()
