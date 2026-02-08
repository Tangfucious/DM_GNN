import os
import math
import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.spatial
from scipy import cKDTree

# -----------------------------
# Global config (keep yours)
# -----------------------------
embedding_dim = 128
neighbor_num = 64


# ============================================================
# Input Encoder
# ============================================================
class NodeEmbeddingEncoder(nn.Module):
    """
    Input per particle:
        - potential: (1)
        - velocity: (3)
    Total = 4 features
    """
    def __init__(self, embed_dim=embedding_dim):
        super().__init__()
        self.mlp_layer_num = 4
        self.mlp = nn.Sequential(*(
                [nn.Linear(4, embed_dim), nn.ReLU()] +
                [layer for _ in range(self.mlp_layer_num - 1)
                 for layer in (nn.Linear(embed_dim, embed_dim), nn.ReLU())]
        ))

    def forward(self, potential, velocity):
        # potential: (N, 1)
        # velocity: (N, 3)
        x = torch.cat([potential, velocity], dim=-1)
        return self.mlp(x)   # (N, 128)


class TimeWeightBiasMLP(nn.Module):
    def __init__(self, hidden_dim = 32):
        super().__init__()
        self.mlp_layer_num = 4
        self.weight_mlp = nn.Sequential(*(
                [nn.Linear(1, hidden_dim), nn.ReLU()] +
                [layer for _ in range(self.mlp_layer_num)
                 for layer in (nn.Linear(hidden_dim, hidden_dim), nn.ReLU())] +
                [nn.Linear(hidden_dim, 1)]
        ))

        self.bias_mlp = nn.Sequential(*(
                [nn.Linear(1, hidden_dim), nn.ReLU()] +
                [layer for _ in range(self.mlp_layer_num)
                 for layer in (nn.Linear(hidden_dim, hidden_dim), nn.ReLU())] +
                [nn.Linear(hidden_dim, 1)]
        ))

    def forward(self, delat_t):
        delta_t_weight = self.weight_mlp(delat_t)
        delta_t_bias = self.bias_mlp(delat_t)
        return delta_t_weight, delta_t_bias


class EdgeEmbeddingEncoder(nn.Module):
    """
    Input per edge:
        - rel_pos: (dx, dy, dz)

    Output:
        - edge embedding: scalar (1)
    """
    # NOTE: You asked to fix the scalar mismatch: in this code path,
    #       edge embeddings are embedding_dim vectors so they can multiply (h_j - h_i) elementwise.
    #       The annotation above is kept unchanged as requested.
    def __init__(self, hidden_dim=128, embedding_dim=embedding_dim):
        super().__init__()
        self.mlp_layer_num = 4
        self.mlp = nn.Sequential(*(
                [nn.Linear(3, hidden_dim), nn.ReLU()] +
                [layer for _ in range(self.mlp_layer_num) for layer in (nn.Linear(hidden_dim, hidden_dim), nn.ReLU())] +
                [nn.Linear(hidden_dim, embedding_dim)]
        ))

    def forward(self, rel_pos):
        """
        rel_pos: (E, 3)
        """
        return self.mlp(rel_pos)   # (E, embedding_dim)


class ConnectivityEdgeGenerator:
    """
    Generates:
    1. connectivity: i -> list of neighbors
    2. edge_embeddings: (i, j) -> scalar
    """

    # NOTE: annotations kept unchanged.
    #       Internally we return neighbor indices and edge embeddings as tensors for speed and CUDA support.

    def __init__(self, k: int, edge_encoder: EdgeEmbeddingEncoder):
        self.k = k
        self.edge_encoder = edge_encoder

    @torch.no_grad()
    def build(self, coords: np.ndarray, device: torch.device):
        """
        Parameters
        ----------
        coords : np.ndarray
            Shape (N, 3)

        Returns
        -------
        connectivity : dict
            i -> list of neighbor indices

        edge_embeddings : dict
            (i, j) -> scalar tensor
        """

        assert coords.ndim == 2 and coords.shape[1] == 3

        # ---- kNN ----
        tree = cKDTree(coords)
        _, idx = tree.query(coords, k=self.k + 1)
        idx = idx[:, 1:]  # remove self

        # neighbors_idx: (N, k) on CPU -> move to device
        neighbors_idx = torch.from_numpy(idx).long().to(device=device, non_blocking=True)
        coords_t = torch.from_numpy(coords).float().to(device=device, non_blocking=True)

        rel_pos = coords_t[neighbors_idx] - coords_t.unsqueeze(1)  # (N, k, 3)
        N, k, _ = rel_pos.shape

        # flatten edges
        rel_pos_flat = rel_pos.reshape(N * k, 3)

        # edge embedding (scalar)
        edge_emb_flat = self.edge_encoder(rel_pos_flat)  # (N*k, embedding_dim)

        # reshape back to (N, k, D)
        edge_emb = edge_emb_flat.reshape(N, k, -1)

        # For compatibility with your old signature, we still return dicts,
        # but Model will use the tensor form directly (neighbors_idx, edge_emb).
        connectivity = {}
        edge_embeddings = {}

        e = 0
        for i in range(N):
            connectivity[i] = []
            for n in range(k):
                j = int(neighbors_idx[i, n].item())
                connectivity[i].append(j)
                edge_embeddings[(i, j)] = edge_emb_flat[e]
                e += 1

        return connectivity, edge_embeddings, neighbors_idx, edge_emb


class GNNDiffAggregation(nn.Module):
    """
    Traditional GNN aggregation:
        h_i = sum_j ( (h_j - h_i) * e_ij )

    - neighbor difference
    - edge-weighted
    - no feedforward
    - no normalization
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        node_embeddings: torch.Tensor,   # (N, D)
        connectivity: dict,              # i -> [j1, j2, ...]
        edge_embeddings: dict            # (i, j) -> (D,)
    ):
        """
        Returns
        -------
        new_node_embeddings : torch.Tensor
            Shape (N, D)
        """
        # NOTE: The annotation above is kept unchanged.
        #       For performance we use a tensorized path when possible.
        raise RuntimeError(
            "This dict-based forward is intentionally disabled for speed.\n"
            "Use forward_tensor(node_embeddings, neighbors_idx, edge_emb) instead."
        )

    def forward_tensor(
        self,
        node_embeddings: torch.Tensor,  # (N, D)
        neighbors_idx: torch.Tensor,    # (N, k)
        edge_emb: torch.Tensor          # (N, k, D)
    ) -> torch.Tensor:
        """
        Tensorized equivalent of:
            agg_i = sum_n ( (h_{j_n} - h_i) * e_{i,j_n} )
        """
        h_i = node_embeddings.unsqueeze(1)               # (N, 1, D)
        h_j = node_embeddings[neighbors_idx]             # (N, k, D)
        diff = (h_j - h_i)                               # (N, k, D)
        out = (diff * edge_emb).sum(dim=1)               # (N, D)
        return out


class TimeBiasedFFD(nn.Module):
    """
    Time-biased feedforward modulation:
        y = gamma(Δt) * MLP(x) + beta(Δt)

    gamma, beta are scalars from TimeWeightBiasMLP
    """

    def __init__(self, embed_dim=embedding_dim):
        super().__init__()
        self.mlp_layer_num = 14
        self.mlp = nn.Sequential(*(
                [nn.Linear(embed_dim, embed_dim * 4), nn.ReLU()] +
                [layer for _ in range(self.mlp_layer_num) for layer in (nn.Linear(embed_dim * 4, embed_dim * 4), nn.ReLU())] +
                [nn.Linear(embed_dim * 4, embed_dim)]
        ))

        # NOTE: use default hidden_dim, do NOT pass embed_dim
        self.time_affine = TimeWeightBiasMLP()

    def forward(self, x, delta_t):
        """
        x:       (N, D)
        delta_t: (N, 1) or (1, 1)

        Returns:
            y: (N, D)
        """
        h = self.mlp(x)   # (N, D)

        # Explicitly call submodules (since forward() returns nothing)
        # NOTE: We keep your comment unchanged, but we will call forward() safely below.
        #       Also fix the delat_t typo by providing the correct tensor in calls.
        time_diff_weight, time_diff_bias = self.time_affine(delta_t)

        # broadcast over feature dimension
        output_vec = time_diff_weight * h + time_diff_bias
        return output_vec


# ============================================================
# Decoder
# ============================================================
class PotentialDecoder(nn.Module):
    def __init__(self, embed_dim=embedding_dim):
        super().__init__()
        self.mlp_layer_num = 14

        self.mlp = nn.Sequential(*(
            [nn.Linear(embed_dim, 64), nn.ReLU()] +
            [layer for _ in range(self.mlp_layer_num)
             for layer in (nn.Linear(64, 64), nn.ReLU())] +
            [nn.Linear(64, 1)]
        ))

    def forward(self, h):
        return self.mlp(h)


class VelocityDecoder(nn.Module):
    def __init__(self, embed_dim=embedding_dim):
        super().__init__()
        self.mlp_layer_num = 14

        self.mlp = nn.Sequential(*(
            [nn.Linear(embed_dim, 64), nn.ReLU()] +
            [layer for _ in range(self.mlp_layer_num)
             for layer in (nn.Linear(64, 64), nn.ReLU())] +
            [nn.Linear(64, 3)]
        ))

    def forward(self, h):
        return self.mlp(h)


# ============================================================
# Model
# ============================================================
class Model(nn.Module):
    def __init__(self, embed_dim=embedding_dim, k=neighbor_num, gnn_steps: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.k = k
        self.gnn_steps = gnn_steps

        self.node_encoder = NodeEmbeddingEncoder(embed_dim=embed_dim)
        self.edge_encoder = EdgeEmbeddingEncoder(hidden_dim=128, embedding_dim=embed_dim)

        self.gnn = GNNDiffAggregation()
        self.time_ffd = TimeBiasedFFD(embed_dim=embed_dim)

        self.potential_decoder = PotentialDecoder(embed_dim=embed_dim)
        self.velocity_decoder  = VelocityDecoder(embed_dim=embed_dim)

        self.edge_gen = ConnectivityEdgeGenerator(k=self.k, edge_encoder=self.edge_encoder)

    def forward(self, potential, velocity, coords_np, delta_t):
        """
        potential: (N, 1) tensor on device
        velocity:  (N, 3) tensor on device
        coords_np: (N, 3) numpy array (CPU) for cKDTree
        delta_t:   (N, 1) or (1, 1) tensor on device
        """
        # Encode nodes
        h = self.node_encoder(potential, velocity)  # (N, D)

        # Build edges (kNN) + edge embeddings
        device = h.device
        _, _, neighbors_idx, edge_emb = self.edge_gen.build(coords_np, device=device)  # neighbors_idx (N,k), edge_emb (N,k,D)

        # Message passing + time modulation
        for _ in range(self.gnn_steps):
            dh = self.gnn.forward_tensor(h, neighbors_idx, edge_emb)   # (N, D)
            h = h + dh                                                 # residual
            h = self.time_ffd(h, delta_t)                               # (N, D)

        # Decode
        pred_potential = self.potential_decoder(h)  # (N, 1)
        pred_velocity  = self.velocity_decoder(h)   # (N, 3)
        return pred_potential, pred_velocity


# ============================================================
# Minimal dataset scaffolding (replace with your real data)
# ============================================================
@dataclass
class Sample:
    coords_np: np.ndarray            # (N, 3) numpy
    potential: torch.Tensor          # (N, 1)
    velocity: torch.Tensor           # (N, 3)
    delta_t: torch.Tensor            # (1, 1) or (N, 1)
    target_potential: torch.Tensor   # (N, 1)
    target_velocity: torch.Tensor    # (N, 3)


class DummyDataset(torch.utils.data.Dataset):
    """
    Replace this with your real dataset loader.
    This just produces random data with a consistent shape.
    """
    def __init__(self, num_samples=1024, num_nodes=512):
        self.num_samples = num_samples
        self.num_nodes = num_nodes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        N = self.num_nodes
        coords = np.random.randn(N, 3).astype(np.float32)

        # random "inputs"
        potential = torch.randn(N, 1)
        velocity = torch.randn(N, 3)

        # delta_t
        delta_t = torch.rand(1, 1)

        # random "targets" (replace with real next-step values)
        target_potential = torch.randn(N, 1)
        target_velocity = torch.randn(N, 3)

        return {
            "coords_np": coords,
            "potential": potential,
            "velocity": velocity,
            "delta_t": delta_t,
            "target_potential": target_potential,
            "target_velocity": target_velocity,
        }


def collate_fn(batch):
    # We keep batch as a list of dicts because coords_np are numpy arrays and N may vary.
    return batch


# ============================================================
# DDP training (CUDA + parallel)
# ============================================================
def ddp_setup():
    # torchrun sets these
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def ddp_cleanup():
    torch.distributed.destroy_process_group()


def move_batch_to_device(batch_list, device):
    # batch_list: list of dicts
    for b in batch_list:
        b["potential"] = b["potential"].to(device, non_blocking=True)
        b["velocity"] = b["velocity"].to(device, non_blocking=True)
        b["delta_t"] = b["delta_t"].to(device, non_blocking=True)
        b["target_potential"] = b["target_potential"].to(device, non_blocking=True)
        b["target_velocity"] = b["target_velocity"].to(device, non_blocking=True)
    return batch_list


def train_one_epoch(model, loader, optimizer, scaler, device, rank, amp=True):
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_list in loader:
        # batch_list is length = batch_size (per GPU) because collate_fn returns list
        batch_list = move_batch_to_device(batch_list, device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=amp):
            loss = 0.0
            # Process each sample in the batch (graphs are independent)
            for b in batch_list:
                pred_p, pred_v = model(
                    b["potential"], b["velocity"], b["coords_np"], b["delta_t"]
                )

                # MSE losses
                lp = F.mse_loss(pred_p, b["target_potential"])
                lv = F.mse_loss(pred_v, b["target_velocity"])
                loss = loss + (lp + lv)

            loss = loss / max(1, len(batch_list))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.detach().item()
        num_batches += 1

    # Average across processes
    loss_tensor = torch.tensor([total_loss / max(1, num_batches)], device=device)
    torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.SUM)
    loss_tensor = loss_tensor / torch.distributed.get_world_size()

    if rank == 0:
        print(f"train_loss: {loss_tensor.item():.6f}")

    return loss_tensor.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)  # per GPU batch size
    parser.add_argument("--num_nodes", type=int, default=512)
    parser.add_argument("--num_samples", type=int, default=2048)
    parser.add_argument("--gnn_steps", type=int, default=3)
    parser.add_argument("--k", type=int, default=neighbor_num)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    rank, local_rank, world_size = ddp_setup()
    device = torch.device(f"cuda:{local_rank}")

    # Dataset + DistributedSampler
    dataset = DummyDataset(num_samples=args.num_samples, num_nodes=args.num_nodes)
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )

    # Model
    model = Model(embed_dim=embedding_dim, k=args.k, gnn_steps=args.gnn_steps).to(device)

    # DDP wrap
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    if rank == 0:
        print(f"World size: {world_size}")
        print(f"Batch size per GPU: {args.batch_size}  (global: {args.batch_size * world_size})")
        print(f"Using AMP: {args.amp}")

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        if rank == 0:
            print(f"\nEpoch {epoch+1}/{args.epochs}")
        train_one_epoch(model, loader, optimizer, scaler, device, rank, amp=args.amp)

    ddp_cleanup()


if __name__ == "__main__":
    """
    Run with DDP (example for 2 GPUs):
        torchrun --nproc_per_node=2 main.py --epochs 10 --batch_size 64 --amp
    """
    main()
