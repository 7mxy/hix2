"""Finish a native weight pack by projecting the token embeddings on CPU."""

import argparse
from pathlib import Path

import numpy as np
import torch
from pack import CHUNK, EPS, VOCAB, H, write


@torch.inference_mode()
def project(dest):
    pending = dest / "prompt_length.pending"
    ready = dest / "prompt_length.0"
    if ready.exists() or not pending.is_file():
        raise ValueError("Expected an unfinished pack from pack.py")

    def read(name, rows):
        pieces = [
            np.fromfile(dest / f"{name}.{i}", dtype=np.float16)
            for i in range((rows * H + CHUNK - 1) // CHUNK)
        ]
        return torch.from_numpy(np.concatenate(pieces)).reshape(rows, H)

    emb = read("embed", VOCAB)
    tail = {name: read(name, H * 2).view(H, 2 * H) for name in ("gate", "up")}
    norm = torch.from_numpy(np.fromfile(dest / "en.0", dtype=np.float32)).view(H)
    # Precompute the embedding half of the tail gate and up projections.
    # Preserve whole rows when splitting this table across files.
    w = torch.cat([tail[name][:, H:].float() for name in ("gate", "up")])
    for i, x in enumerate(emb.split(CHUNK // (2 * H))):
        h = x.float()
        y = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + EPS) * norm) @ w.T
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite tail projections")
        write(dest / f"proj.{i}", y)

    pending.rename(ready)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    project(parser.parse_args().dest)
