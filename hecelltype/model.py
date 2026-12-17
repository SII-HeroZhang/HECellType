"""STFlow-compatible classifier for one unpadded field at a time.

Module names follow the trained state_dict. The 50-channel state is latent,
initialized at zero. No expression matrix or flow sampler is involved.
"""

import torch
from torch import nn
from torch.nn import functional as F


def neighbors(coords, k=8, block=512):
    """Exact Euclidean top-k with self excluded, using bounded query batches."""
    n = len(coords)
    if coords.shape != (n, 2) or not torch.isfinite(coords).all():
        raise ValueError("Expected finite N x 2 coordinates")
    if not 0 < k < n or block < 1:
        raise ValueError(f"Need at least {k + 1} centres and a positive block size")
    result = []
    for start in range(0, n, block):
        query = coords[start : start + block]
        distance = (query[:, None] - coords[None]).norm(dim=-1)
        i = torch.arange(len(query), device=coords.device)
        distance[i, i + start] = torch.inf
        result.append(distance.topk(k, largest=False).indices)
    return torch.cat(result)


def geometry(coords, index):
    """Four sign choices of the two local principal axes, plus centre distance."""
    delta = coords[index] - coords[:, None]
    centred = delta - delta.mean(dim=1, keepdim=True)
    cov = centred.transpose(1, 2) @ centred
    axes = torch.linalg.eigh(cov, UPLO="U").eigenvectors
    signs = coords.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    frames = axes[:, None] * signs[None, :, None, :]
    local = torch.einsum("nkd,nfda->nfka", centred, frames)
    radius = delta.norm(dim=-1)[:, None, :, None].expand(-1, 4, -1, -1)
    return torch.cat([local, radius], -1)


class Gated(nn.Module):
    def __init__(self, inp, width, out, drop):
        super().__init__()
        self.fc1 = nn.Linear(inp, width)
        self.norm = nn.LayerNorm(width // 2)
        self.fc2 = nn.Linear(width // 2, out)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        gate, value = self.fc1(x).chunk(2, -1)
        return self.drop(self.fc2(self.norm(self.drop(F.silu(gate) * value))))


class Readout(nn.Module):
    def __init__(self, d, out, drop):
        super().__init__()
        self.output = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.LayerNorm(d),
            nn.Dropout(drop),
            nn.Linear(d, out),
        )

    def forward(self, x):
        return self.output(x)


class SpatialAttention(nn.Module):
    def __init__(self, d, e, h, state, drop, attn_drop):
        super().__init__()
        self.h = h
        self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 3))
        self.edge_trans = Gated(3, e, e, drop)
        self.mlp_attn = Gated((2 * d + e) // h + state, d, 1, drop)
        self.W_output = Gated(d + e, d, d, drop)
        self.attn_dropout = nn.Dropout(attn_drop)

    def forward(self, x, state, index, geom):
        n, k = index.shape
        q, key, value = [
            v.reshape(n, self.h, -1) for v in self.layernorm_qkv(x).chunk(3, -1)
        ]
        edge = self.edge_trans(geom).mean(1).reshape(n, k, self.h, -1)
        delta = state[index] - state[:, None]
        pair = torch.cat(
            (
                q[:, None].expand(-1, k, -1, -1),
                key[index],
                edge,
                delta[:, :, None].expand(-1, -1, self.h, -1),
            ),
            dim=-1,
        )
        logits = self.mlp_attn(pair).squeeze(-1).transpose(1, 2)
        weight = self.attn_dropout(logits.softmax(-1))

        def pool(v):
            return torch.einsum("nhk,nkhd->nhd", weight, v).flatten(1)

        return self.W_output(torch.cat((pool(value[index]), pool(edge)), dim=-1))


class Block(nn.Module):
    def __init__(self, d, e, h, state, drop, attn_drop):
        super().__init__()
        self.attn = SpatialAttention(d, e, h, state, drop, attn_drop)
        self.mlp = Gated(d, 4 * d, d, drop)
        self.gene_updater = Readout(d, state, drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x, state, index, geom):
        x = x + self.attn(x, state, index, geom)
        x = x + self.mlp(x)
        return x, self.drop(self.gene_updater(x))


DEFAULTS = {
    "feature_dim": 1536,
    "hidden_dim": 128,
    "pairwise_hidden_dim": 128,
    "n_layers": 4,
    "n_heads": 4,
    "n_neighbors": 8,
    "n_genes": 50,
    "activation": "swiglu",
    "dropout": 0.2,
    "attn_dropout": 0.2,
}


class CellClassifier(nn.Module):
    def __init__(self, classes, config=None):
        super().__init__()
        cfg = DEFAULTS | (config or {})
        d, e, h = [cfg[k] for k in ("hidden_dim", "pairwise_hidden_dim", "n_heads")]
        self.state_dim = cfg["n_genes"]
        self.k = cfg["n_neighbors"]
        if (
            cfg["activation"] != "swiglu"
            or d % h
            or e % h
            or d % 2
            or e % 2
            or cfg["n_layers"] < 1
        ):
            raise ValueError("Unsupported checkpoint architecture")
        self.extractor = nn.Module()
        self.extractor.image_transform = nn.Linear(cfg["feature_dim"], d)
        self.extractor.backbone = nn.Module()
        self.extractor.backbone.blks = nn.ModuleList(
            Block(d, e, h, self.state_dim, cfg["dropout"], cfg["attn_dropout"])
            for _ in range(cfg["n_layers"])
        )
        self.head = Readout(d, classes, cfg["dropout"])

    def forward(self, features, coords, index=None):
        if features.ndim != 2 or len(features) != len(coords):
            raise ValueError("Expected one feature vector per centre")
        if index is None:
            index = neighbors(coords, self.k)
        geom = geometry(coords, index)
        x = self.extractor.image_transform(features)
        state = x.new_zeros((len(x), self.state_dim))
        for block in self.extractor.backbone.blks:
            x, state = block(x, state, index, geom)
        return self.head(x)
