"""The frozen ESM representation and its matched avGFP structure-token ablation."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ESM2 = "facebook/esm2_t33_650M_UR50D"
ESM3 = "esm3_sm_open_v1"
MODES = {
    "ESM-2 sequence": (ESM2, 1280, "transformers"),
    "ESM3 sequence": (ESM3, 1536, "esm"),
    "ESM3 structure tokens": (ESM3, 1536, "esm"),
}


@dataclass(frozen=True)
class Deltas:
    values: np.ndarray
    offsets: np.ndarray

    def mean(self):
        return np.add.reduceat(self.values, self.offsets[:-1], axis=0) / np.diff(self.offsets)[:, None]

    def doubles(self, rows):
        start = self.offsets[rows]
        if not np.all(np.diff(self.offsets)[rows] == 2):
            raise ValueError("The pairwise comparison requires two per-site vectors per variant")
        return self.values[start[:, None] + np.arange(2)]


def embedding_predictor(mode, reference, backbone, device):
    import torch

    if mode == "ESM-2 sequence":
        from transformers import AutoTokenizer, EsmModel

        tokenizer = AutoTokenizer.from_pretrained(ESM2)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = EsmModel.from_pretrained(ESM2, torch_dtype=dtype).to(device).eval()

        def hidden(sequences):
            inputs = tokenizer(sequences, return_tensors="pt").to(device)
            return model(**inputs).last_hidden_state

    else:
        from esm.models.esm3 import ESM3 as ESM3Model
        from esm.sdk.api import ESMProtein

        # ESM3's raw forward creates float32 confidence features. Use
        # autocast on GPUs with native BF16, and keep the T4 path in FP32.
        use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
        load_device = device if use_bf16 else torch.device("cpu")
        model = ESM3Model.from_pretrained(ESM3, device=load_device)
        if not use_bf16:
            model = model.float().to(device)
        model.eval()
        structure = None
        if mode == "ESM3 structure tokens":
            atom37 = torch.full((len(reference), 37, 3), torch.nan)
            atom37[:, :3] = torch.from_numpy(backbone)
            encoded = model.encode(ESMProtein(sequence=reference, coordinates=atom37))
            structure = encoded.structure.clone().to(device)
            missing = torch.from_numpy(~np.isfinite(backbone).all(axis=(1, 2))).to(device)
            structure[1:-1].masked_fill_(missing, model.tokenizers.structure.mask_token_id)
            if not (structure[1:-1] < model.tokenizers.structure.mask_token_id).any():
                raise ValueError("No usable avGFP structure tokens")

        def hidden(sequences):
            tokens = torch.stack([model.encode(ESMProtein(sequence=s)).sequence for s in sequences])
            tracks = {"sequence_tokens": tokens.to(device)}
            if structure is not None:
                tracks["structure_tokens"] = structure.expand(len(sequences), -1)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                return model.forward(**tracks).embeddings

    return hidden


def collect_deltas(frame, reference, hidden, batch_size, expected_width):
    """Extract a separate contextual delta for each annotated mutated site."""
    wt = hidden([reference])[0].float()
    if tuple(wt.shape) != (len(reference) + 2, expected_width):
        raise ValueError(f"Unexpected reference embedding shape: {tuple(wt.shape)}")
    rows = []
    for start in range(0, len(frame), batch_size):
        batch = frame.iloc[start : start + batch_size]
        reps = hidden(batch.sequence.tolist()).float()
        if reps.shape[1:] != wt.shape:
            raise ValueError("Mutant embedding shape differs from the reference")
        # ProteinGym positions are 1-based. The first residue follows the BOS token.
        for rep, positions in zip(reps, batch.positions, strict=True):
            positions = list(positions)
            rows.append((rep[positions] - wt[positions]).cpu().numpy())
        completed = start + len(batch)
        if completed == len(frame) or completed // 256 > start // 256:
            print(f"  Embedded {completed}/{len(frame)} variants", flush=True)
    return Deltas(np.concatenate(rows).astype(np.float32), np.r_[0, np.cumsum(frame.depth)])


def cached_deltas(frame, reference, backbone, mode, cache, device, batch_size):
    import torch

    checkpoint, width, library = MODES[mode]
    digest = sha256(frame[["variant_id", "sequence"]].to_csv(index=False).encode()).hexdigest()
    manifest = {
        "mode": mode,
        "checkpoint": checkpoint,
        "variants_sha256": digest,
        "reference_sha256": sha256(reference.encode()).hexdigest(),
        "template_sha256": (
            sha256(backbone.tobytes()).hexdigest() if mode == "ESM3 structure tokens" else None
        ),
        "library": f"{library}=={version(library)}",
        "torch": version("torch"),
        "device": device.type,
        "cuda": torch.version.cuda,
        "gpu_capability": torch.cuda.get_device_capability(device) if device.type == "cuda" else None,
        "batch_size": batch_size,
        "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    fingerprint = json.dumps(manifest, sort_keys=True)
    path = cache / f"{sha256(fingerprint.encode()).hexdigest()}.npz"
    if path.exists():
        with np.load(path) as data:
            if data["manifest"].item() != fingerprint:
                raise ValueError("Embedding cache metadata does not match the assay")
            deltas = Deltas(data["values"], data["offsets"])
    else:
        print(f"Extracting {mode} deltas for {len(frame)} sequences", flush=True)
        with torch.inference_mode():
            hidden = embedding_predictor(mode, reference, backbone, device)
            deltas = collect_deltas(frame, reference, hidden, batch_size, width)
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as handle:
            temp = Path(handle.name)
            try:
                np.savez(handle, values=deltas.values, offsets=deltas.offsets, manifest=fingerprint)
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        temp.replace(path)
    if (
        not np.array_equal(deltas.offsets, np.r_[0, np.cumsum(frame.depth)])
        or deltas.values.shape != (deltas.offsets[-1], width)
        or not np.isfinite(deltas.values).all()
    ):
        raise ValueError("Embedding shape, mutation depth, or numeric validation failed")
    return deltas, manifest
