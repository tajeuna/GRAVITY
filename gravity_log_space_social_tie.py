#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 18:23:54 2026

@author: tajeet01
"""

"""
Enhanced Log-Space Social Tie GNN
==================================

Clean modular structure with:
1. SocialTieComputer: Multiple methods for computing ground truth social ties
2. SocialTieGNN: Neural network for learning social ties
3. SocialTieTrainer: Training and evaluation pipeline
4. SocialTieEvaluator: Comprehensive evaluation metrics and visualizations

Requirements:
  pip install torch torch-geometric torch-scatter networkx matplotlib seaborn scipy
"""

import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List, Union
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, softmax
from torch_scatter import scatter_add
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm
import warnings

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter
import math

# ========================================================================
# UTILITY FUNCTIONS
# ========================================================================

def get_device() -> torch.device:
    """Auto-detect best available device with MPS fallback."""
    # Always use CPU for now due to MPS compatibility issues
    device = torch.device("cpu")
    print("⚠ Using CPU (MPS not fully supported for PyG operations)")
    
    # Optional: Keep for future reference
    # if torch.cuda.is_available():
    #     device = torch.device("cuda")
    #     print("✓ Using CUDA")
    # elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    #     # MPS has issues with scatter operations, use CPU instead
    #     device = torch.device("cpu")
    #     print("⚠ MPS available but using CPU (scatter operations not fully supported on MPS)")
    # else:
    #     device = torch.device("cpu")
    #     print("✓ Using CPU")
    
    return device

# def get_device() -> torch.device:
#     """Auto-detect best available device."""
#     if torch.cuda.is_available():
#         device = torch.device("cuda")
#         print("✓ Using CUDA")
#     elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
#         device = torch.device("mps")
#         print("✓ Using MPS")
#     else:
#         device = torch.device("cpu")
#         print("✓ Using CPU")
#     return device

def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@dataclass
class DataSplit:
    """Container for train/val/test splits."""
    train: Data
    val: Data
    test: Data
    train_indices: Optional[torch.Tensor] = None
    val_indices: Optional[torch.Tensor] = None
    test_indices: Optional[torch.Tensor] = None

# ========================================================================
# SOCIAL TIE COMPUTER (Ground Truth)
# ========================================================================

class SocialTieComputer:
    """
    Compute social ties using multiple methods with scalable approximations.
    """
    
    def __init__(self, 
                 data: Data,
                 method: str = 'auto',
                 max_hops: int = 3,
                 sparsity: float = 0.01,
                 device: torch.device = None,
                 verbose: bool = True):
        
        self.data = data
        self.N = data.num_nodes
        self.edge_index = data.edge_index
        self.method = method
        self.max_hops = max_hops
        self.sparsity = sparsity
        self.verbose = verbose
        
        # Set device
        self.device = device if device is not None else get_device()
        
        # Handle edge weights - check if it exists and is not None
        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            self.edge_weight = data.edge_weight.to(self.device)
        else:
            self.edge_weight = torch.ones(data.edge_index.shape[1], device=self.device)
        
        # Move edge_index to device
        self.edge_index = self.edge_index.to(self.device)
        
        # Choose method automatically if 'auto'
        if method == 'auto':
            self.method = self._auto_select_method()
        
        if verbose:
            print(f"SocialTieComputer: N={self.N}, method='{self.method}', max_hops={max_hops}")
    
    def _auto_select_method(self) -> str:
        """Automatically select computation method based on graph size."""
        if self.N <= 1000:
            return 'exact'  # Small graph, can compute exactly
        elif self.N <= 10000:
            return 'spectral'  # Medium graph, use spectral approximation
        elif self.N <= 100000:
            return 'random_walk'  # Large graph, use random walk
        else:
            return 'sparse'  # Massive graph, use sparse approximation
    
    def compute(self, 
                symmetric: bool = False,
                normalize: bool = True) -> torch.Tensor:
        """
        Compute social ties using selected method.
        """
        if self.verbose:
            print(f"Computing social ties using {self.method} method...")
        
        if self.method == 'exact':
            T = self._compute_exact()
        elif self.method == 'spectral':
            T = self._compute_spectral_approximation()
        elif self.method == 'random_walk':
            T = self._compute_random_walk()
        elif self.method == 'sparse':
            T = self._compute_sparse_approximation()
        else:
            raise ValueError(f"Unknown method: {self.method}")
        
        # Post-processing
        if symmetric:
            T = 0.5 * (T + T.T)
        
        if normalize:
            T = self._normalize_ties(T)
        
        # Set diagonal to 1.0 (self-tie)
        T.fill_diagonal_(1.0)
        
        if self.verbose:
            print(f"✓ Computed {self.method} social ties: shape={T.shape}")
        
        return T
    
    def _compute_exact(self) -> torch.Tensor:
        """Exact computation using shortest paths (Eq. 3)."""
        if self.N > 5000:
            warnings.warn(f"Exact computation on {self.N} nodes may be slow. Consider using approximation.")
        
        # Convert to NetworkX for path computation
        try:
            G = nx.Graph()
            G.add_nodes_from(range(self.N))
            
            # Add edges with weights
            for i in range(self.edge_index.shape[1]):
                src = self.edge_index[0, i].item()
                dst = self.edge_index[1, i].item()
                weight = self.edge_weight[i].item()
                G.add_edge(src, dst, weight=float(weight))
                
        except ImportError:
            raise ImportError("NetworkX required for exact computation")
        
        # Precompute all shortest paths
        if self.verbose:
            print("  Computing shortest paths...")
        
        try:
            paths = dict(nx.all_pairs_shortest_path(G))
        except MemoryError:
            raise MemoryError(f"Graph too large ({self.N} nodes) for exact path computation")
        
        # Initialize tie matrix
        T = torch.zeros(self.N, self.N, device=self.device)
        
        # Get adjacency matrix with weights
        adj = self._get_adjacency_matrix()
        
        # Compute ties using Eq. (3)
        if self.verbose:
            print("  Computing exact ties...")
            iter_range = tqdm(range(self.N), desc="  Processing nodes") if self.N > 100 else range(self.N)
        else:
            iter_range = range(self.N)
        
        for i in iter_range:
            for j in range(self.N):
                if i == j:
                    T[i, j] = 1.0
                    continue
                
                try:
                    path = paths[i][j]
                except KeyError:
                    T[i, j] = 0.0
                    continue
                
                # Compute product along path
                tie_product = 1.0
                for k in range(len(path) - 1):
                    u, v = path[k], path[k+1]
                    
                    # Get degrees (sum of edge weights)
                    deg_u = adj[u].sum().item()
                    deg_v = adj[v].sum().item()
                    
                    # Avoid division by zero
                    if deg_u == 0 or deg_v == 0:
                        tie_product = 0.0
                        break
                    
                    # Ratio from Eq. (3)
                    denominator = max(deg_u, deg_v)
                    tie_product *= deg_u / denominator
                
                T[i, j] = tie_product
        
        return T
    
    def _compute_spectral_approximation(self) -> torch.Tensor:
        """Spectral approximation using normalized adjacency powers."""
        A = self._get_adjacency_matrix()
        
        # Normalize adjacency matrix
        D = A.sum(dim=1)
        D_inv_sqrt = torch.pow(D + 1e-10, -0.5)
        D_inv_sqrt_mat = torch.diag(D_inv_sqrt)
        
        A_norm = torch.mm(torch.mm(D_inv_sqrt_mat, A), D_inv_sqrt_mat)
        
        # Compute spectral powers with decay
        T = torch.zeros(self.N, self.N, device=self.device)
        A_power = torch.eye(self.N, device=self.device)
        
        decay_factor = 0.5  # Decay with distance
        
        for k in range(1, self.max_hops + 1):
            A_power = torch.mm(A_power, A_norm)
            T += (decay_factor ** k) * A_power
        
        # Ensure positive values
        T = torch.clamp(T, min=0)
        
        return T
    
    def _compute_random_walk(self) -> torch.Tensor:
        """Approximate using random walk with restart."""
        A = self._get_adjacency_matrix()
        
        # Normalize to transition matrix
        D_inv = torch.diag(1.0 / (A.sum(dim=1) + 1e-10))
        P = torch.mm(D_inv, A)  # Transition matrix
        
        # Random walk with restart
        alpha = 0.85  # Restart probability
        I = torch.eye(self.N, device=self.device)
        
        # Approximate using power iteration
        if self.N > 10000:
            T = self._random_walk_iterative(P, alpha, max_iter=20)
        else:
            T = alpha * torch.inverse(I - (1 - alpha) * P)
        
        return T
    
    def _random_walk_iterative(self, P: torch.Tensor, alpha: float, max_iter: int = 20) -> torch.Tensor:
        """Iterative random walk computation."""
        T = torch.eye(self.N, device=self.device)
        R = torch.eye(self.N, device=self.device)
        
        for _ in range(max_iter):
            R = (1 - alpha) * torch.mm(P, R)
            T = T + R
        
        return alpha * T
    
    def _get_adjacency_matrix(self) -> torch.Tensor:
        """Build adjacency matrix from edge_index and edge_weight."""
        adj = torch.zeros(self.N, self.N, device=self.device)
        
        for i in range(self.edge_index.shape[1]):
            src = self.edge_index[0, i].item()
            dst = self.edge_index[1, i].item()
            weight = self.edge_weight[i].item()
            
            adj[src, dst] = weight
            adj[dst, src] = weight  # Undirected
        
        return adj
    
    def _normalize_ties(self, T: torch.Tensor) -> torch.Tensor:
        """Normalize tie matrix to [0, 1] range."""
        T_min = T.min()
        T_max = T.max()
        
        if T_max > T_min:
            T = (T - T_min) / (T_max - T_min)
        
        return torch.clamp(T, 0, 1)
    
    def compute_for_split(self, data_split: DataSplit) -> Dict[str, torch.Tensor]:
        """
        Compute social ties for each split in a DataSplit object.
        
        Args:
            data_split: DataSplit containing train/val/test graphs
        
        Returns:
            Dictionary with keys: 'train', 'val', 'test' containing social tie matrices
        """
        ties = {}
        
        for split_name, graph in [('train', data_split.train), 
                                  ('val', data_split.val), 
                                  ('test', data_split.test)]:
            if self.verbose:
                print(f"\nComputing ground truth social ties for {split_name} split...")
            
            # Create a new computer for this graph
            split_computer = SocialTieComputer(
                data=graph,
                method=self.method,
                max_hops=self.max_hops,
                device=self.device,
                verbose=self.verbose
            )
            
            ties[split_name] = split_computer.compute()
        
        return ties

# ========================================================================
# SOCIAL TIE GNN MODEL
# ========================================================================

class EdgeGates(nn.Module):
    """Learns per-edge factors and attention logits in log-space."""
    
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),  # [factor_raw, attn_logit]
        )
        
        # Better initialization
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, log_s_u, log_s_v, log_w_uv):
        x = torch.stack([log_s_u, log_s_v, log_w_uv], dim=-1)  # [E, 3]
        out = self.net(x)  # [E, 2]
        factor = torch.sigmoid(out[:, 0])  # (0, 1)
        attn_logit = out[:, 1]  # R
        return factor, attn_logit
    


class LogSpaceSocialTieGNN(nn.Module):
    """
    GNN for learning log-space social ties based on the paper formulation.
    
    Instead of operating in [0,1] space, this model:
    1. Works entirely in log-space (predicts log-tie scores)
    2. Uses additive accumulation as per Eq. (4) in paper
    3. Outputs can be exponentiated to get t_{i,j} ∈ [0,1]
    """
    
    def __init__(self, steps: int = 4, hidden: int = 64):
        super().__init__()
        self.steps = steps
        
        # MLP for edge-level attenuation (Eq. 4: -ReLU(log d_β - log d_α))
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, hidden),      # Input: [log d_α, log d_β]
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)       # Output: attenuation score
        )
        
        # Node feature transformation
        self.node_transform = nn.Linear(1, hidden)
        
        # Aggregation MLP (for accumulating along paths)
        self.agg_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)       # Output: log-tie score
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stable log-space learning."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, data, src_nodes: torch.Tensor) -> torch.Tensor:
        """
        Predict log-space social ties from source nodes to all other nodes.
        
        Args:
            data: Graph with edge_index, edge_weight
            src_nodes: Source vertices [B]
        
        Returns:
            log_h: [B, N] log-tie predictions (can be exponentiated to get t ∈ [0,1])
        """
        device = data.edge_index.device
        N = data.num_nodes
        
        # Get edge_index
        edge_index = data.edge_index.to(device)
        src_e, dst_e = edge_index[0], edge_index[1]
        
        # Compute node strengths (degrees) d_α
        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            edge_weight = data.edge_weight.to(device)
        else:
            edge_weight = torch.ones(edge_index.shape[1], device=device)
        
        # Compute degrees: d_α = ∑_{τ∈N_α} ω_{α,τ}
        d = scatter(edge_weight, src_e, dim=0, dim_size=N, reduce='sum')
        d = d + 1  # Add 1 for stability (as in paper: log(d_i + 1))
        
        # Log-degrees: h_i^{(0)} = log(d_i + 1)
        eps = 1e-12
        log_d = torch.log(d.clamp_min(eps))
        
        # Initialize node features
        h = self.node_transform(log_d.unsqueeze(-1))  # [N, hidden]
        
        # K-step message passing (implicit path aggregation)
        for step in range(self.steps):
            # Compute edge attenuations based on current node features
            # This approximates -ReLU(log d_β - log d_α)
            h_src = h[src_e]
            h_dst = h[dst_e]
            edge_att = self.edge_mlp(torch.cat([h_src, h_dst], dim=-1))  # [E, 1]
            
            # Aggregate messages
            messages = scatter(edge_att.squeeze(-1), dst_e, dim=0, dim_size=N, reduce='mean')
            
            # Update node features
            h = h + F.relu(self.agg_mlp(messages.unsqueeze(-1)))
        
        # For each source node, predict log-tie scores to all nodes
        B = src_nodes.shape[0]
        src_nodes = src_nodes.to(device)
        
        # Get source and target features
        h_src = h[src_nodes]  # [B, hidden]
        h_all = h.unsqueeze(0).expand(B, -1, -1)  # [B, N, hidden]
        
        # Predict log-tie scores: Predictor(h_i^{(K)}, h_j^{(K)})
        # Concatenate source and target features
        combined = torch.cat([h_src.unsqueeze(1).expand(-1, N, -1), h_all], dim=-1)
        log_ties = self.agg_mlp(combined).squeeze(-1)  # [B, N]
        
        # Apply constraint: log-ties should be ≤ 0 (so t ≤ 1)
        log_ties = F.tanh(log_ties) * (-1.0)  # Map to [-1, 0]
        
        return log_ties


class SocialTieGNN(nn.Module):
    """
    Source-conditioned propagation in log-space for social tie prediction.
    """
    
    def __init__(self, steps: int = 4, hidden_edge: int = 64):
        super().__init__()
        self.steps = steps
        self.gates = EdgeGates(hidden=hidden_edge)
    
    def forward(self, data: Data, src_nodes: torch.Tensor) -> torch.Tensor:
        """
        Predict social ties from source nodes to all other nodes.
        
        Args:
            data: Graph with edge_index, edge_weight
            src_nodes: Source vertices [B]
        
        Returns:
            h: [B, N] social tie predictions in [0,1]
        """
        device = data.edge_index.device
        N = data.num_nodes
        
        # Ensure tensors are on the same device
        edge_index = data.edge_index.to(device)
        # edge_weight = data.edge_weight.to(device) if hasattr(data, 'edge_weight') else torch.ones(
        #     edge_index.shape[1], device=device)
        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            edge_weight = data.edge_weight.to(device)
        else:
            edge_weight = torch.ones(edge_index.shape[1], device=device)
        
        src_e = edge_index[0]
        dst_e = edge_index[1]
        
        # Compute node strengths
        s = scatter_add(edge_weight, src_e, dim=0, dim_size=N).to(device)
        
        eps = 1e-12
        log_s = torch.log(s.clamp_min(eps))
        log_w = torch.log(edge_weight.clamp_min(eps))
        
        # Learn edge factors and attention
        f_uv, attn_logit = self.gates(log_s[src_e], log_s[dst_e], log_w)
        alpha = softmax(attn_logit, dst_e)  # Σ_u alpha_{u->v} = 1
        
        # Initialize: one-hot at source
        B = src_nodes.numel()
        src_nodes = src_nodes.to(device)
        h = torch.zeros((B, N), device=device, dtype=torch.float)
        h[torch.arange(B, device=device), src_nodes] = 1.0
        
        # L-step propagation
        for step in range(self.steps):
            cand = h[:, src_e] * f_uv.unsqueeze(0)  # [B, E] in [0,1]
            weighted = cand * alpha.unsqueeze(0)  # Convex combination
            
            h_next = torch.zeros((B, N), device=device, dtype=torch.float)
            for b in range(B):
                h_next[b] = scatter_add(weighted[b], dst_e, dim=0, dim_size=N)
            
            h = h_next.clamp(0.0, 1.0)  # Ensure [0,1]
        
        return h

# ========================================================================
# SOCIAL TIE TRAINER
# ========================================================================

# class SocialTieTrainer:
#     """Training and evaluation pipeline for LogSpaceSocialTieGNN."""
    
#     def __init__(self, 
#                  model: LogSpaceSocialTieGNN,
#                  data_split: DataSplit,
#                  ground_truth_ties: Dict[str, torch.Tensor],
#                  device: torch.device = None,
#                  verbose: bool = True):
        
#         self.model = model
#         self.data_split = data_split
#         self.ground_truth = ground_truth_ties
#         self.verbose = verbose
        
#         # Set device
#         self.device = device if device is not None else get_device()
#         self.model = self.model.to(self.device)
        
#         # Move data to device
#         self.data_split.train = self.data_split.train.to(self.device)
#         self.data_split.val = self.data_split.val.to(self.device)
#         self.data_split.test = self.data_split.test.to(self.device)
        
#         # Move ground truth to device
#         for key in self.ground_truth:
#             self.ground_truth[key] = self.ground_truth[key].to(self.device)
        
#         # Generate training pairs (in log-space)
#         self.train_pairs = self._generate_pairs('train')
#         self.val_pairs = self._generate_pairs('val')
#         self.test_pairs = self._generate_pairs('test')
        
#         if verbose:
#             print(f"SocialTieTrainer initialized:")
#             print(f"  Device: {self.device}")
#             print(f"  Training pairs: {len(self.train_pairs[0])}")
#             print(f"  Validation pairs: {len(self.val_pairs[0])}")
#             print(f"  Test pairs: {len(self.test_pairs[0])}")
    
#     def _generate_pairs(self, split: str, max_pairs: int = 1000) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         """
#         Generate (source, destination, ground_truth) pairs for training.
#         Ground truth is already in log-space.
#         """
#         T = self.ground_truth[split]
#         N = T.shape[0]
        
#         # Convert to log-space with stability
#         eps = 1e-12
#         log_T = torch.log(T.clamp_min(eps))
        
#         # Generate random pairs
#         n_pairs = min(max_pairs, N * N)
        
#         # Create all possible pairs and sample
#         all_pairs = torch.combinations(torch.arange(N, device=self.device), r=2)
#         all_pairs = torch.cat([all_pairs, all_pairs.flip(1)], dim=0)  # Include both directions
        
#         if len(all_pairs) > n_pairs:
#             indices = torch.randperm(len(all_pairs), device=self.device)[:n_pairs]
#             pairs = all_pairs[indices]
#         else:
#             pairs = all_pairs
#             n_pairs = len(pairs)
        
#         src_nodes = pairs[:, 0]
#         dst_nodes = pairs[:, 1]
        
#         # Get log-space ground truth values
#         y_true = log_T[src_nodes, dst_nodes]
        
#         return src_nodes, dst_nodes, y_true
    
#     def train(self, 
#               epochs: int = 50,
#               lr: float = 1e-3,
#               batch_size: int = 64,
#               patience: int = 10) -> Dict[str, List[float]]:
#         """
#         Train the LogSpaceSocialTieGNN model.
        
#         Returns:
#             history: Dictionary with training history
#         """
#         optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        
#         # Initialize tracking variables
#         best_val_loss = float("inf")
#         best_state = None
#         patience_counter = 0
        
#         history = {
#             'train_loss': [],
#             'val_loss': [],
#             'val_mae': [],
#             'val_pearson': []
#         }
        
#         if self.verbose:
#             print(f"\n{'='*70}")
#             print(f"Training LogSpaceSocialTieGNN")
#             print(f"{'='*70}")
#             print(f"Epochs: {epochs}, LR: {lr}, Batch size: {batch_size}")
#             print(f"{'='*70}\n")
        
#         for epoch in range(1, epochs + 1):
#             # Training phase
#             self.model.train()
#             train_loss = 0.0
#             n_batches = 0
            
#             # Create batches
#             n_train = len(self.train_pairs[0])
#             indices = torch.randperm(n_train, device=self.device)
            
#             for start in range(0, n_train, batch_size):
#                 batch_idx = indices[start:start + batch_size]
                
#                 src_batch = self.train_pairs[0][batch_idx]
#                 dst_batch = self.train_pairs[1][batch_idx]
#                 y_true_batch = self.train_pairs[2][batch_idx]
                
#                 # Forward pass (predicts log-ties)
#                 log_H = self.model(self.data_split.train, src_batch)
#                 y_pred_batch = log_H[torch.arange(log_H.size(0), device=self.device), dst_batch]
                
#                 # MSE loss in log-space
#                 loss = F.mse_loss(y_pred_batch, y_true_batch)
                
#                 # Backward pass
#                 optimizer.zero_grad()
#                 loss.backward()
#                 torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
#                 optimizer.step()
                
#                 train_loss += loss.item()
#                 n_batches += 1
            
#             avg_train_loss = train_loss / max(1, n_batches)
#             history['train_loss'].append(avg_train_loss)
            
#             # Validation phase
#             if epoch % 5 == 0 or epoch == 1:
#                 val_metrics = self.evaluate(split='val', batch_size=batch_size)
                
#                 history['val_loss'].append(val_metrics['mse_log'])
#                 history['val_mae'].append(val_metrics['mae_log'])
#                 history['val_pearson'].append(val_metrics['pearson_log'])
                
#                 if self.verbose:
#                     print(f"Epoch {epoch:3d} | "
#                           f"Train Loss: {avg_train_loss:.4f} | "
#                           f"Val MSE_log: {val_metrics['mse_log']:.4f} | "
#                           f"Val Pearson_log: {val_metrics['pearson_log']:.3f}")
                
#                 # Early stopping check
#                 if val_metrics['mse_log'] < best_val_loss:
#                     best_val_loss = val_metrics['mse_log']
#                     best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
#                     patience_counter = 0
#                 else:
#                     patience_counter += 1
                
#                 if patience_counter >= patience:
#                     if self.verbose:
#                         print(f"\nEarly stopping at epoch {epoch}")
#                     break
        
#         # Restore best model
#         if best_state is not None:
#             self.model.load_state_dict(best_state)
#             if self.verbose:
#                 print(f"\n✓ Restored best model (val_loss={best_val_loss:.4f})")
        
#         return history
    
#     def evaluate(self, 
#                  split: str = 'test',
#                  batch_size: int = 128) -> Dict[str, float]:
#         """
#         Evaluate model performance on a specific split.
        
#         Args:
#             split: 'train', 'val', or 'test'
#             batch_size: Batch size for evaluation
        
#         Returns:
#             metrics: Dictionary of evaluation metrics
#         """
#         self.model.eval()
        
#         if split == 'train':
#             data = self.data_split.train
#             src_nodes, dst_nodes, y_true_log = self.train_pairs
#         elif split == 'val':
#             data = self.data_split.val
#             src_nodes, dst_nodes, y_true_log = self.val_pairs
#         elif split == 'test':
#             data = self.data_split.test
#             src_nodes, dst_nodes, y_true_log = self.test_pairs
#         else:
#             raise ValueError(f"Unknown split: {split}")
        
#         eps = 1e-12
#         y_pred_log_all = []
        
#         with torch.no_grad():
#             for start in range(0, len(src_nodes), batch_size):
#                 end = min(start + batch_size, len(src_nodes))
                
#                 src_batch = src_nodes[start:end]
#                 dst_batch = dst_nodes[start:end]
                
#                 # Forward pass (predicts log-ties)
#                 log_H = self.model(data, src_batch)
#                 y_pred_log_batch = log_H[torch.arange(log_H.size(0), device=self.device), dst_batch]
                
#                 y_pred_log_all.append(y_pred_log_batch.cpu())
        
#         y_pred_log = torch.cat(y_pred_log_all)
#         y_true_log = y_true_log.cpu()
        
#         # Convert back to original space for some metrics
#         y_pred = torch.exp(y_pred_log)
#         y_true = torch.exp(y_true_log)
        
#         # Compute metrics
#         metrics = {}
        
#         # Log-space metrics (primary)
#         metrics['mse_log'] = F.mse_loss(y_pred_log, y_true_log).item()
#         metrics['mae_log'] = F.l1_loss(y_pred_log, y_true_log).item()
        
#         # Original space metrics (for comparison)
#         metrics['mse'] = F.mse_loss(y_pred, y_true).item()
#         metrics['mae'] = F.l1_loss(y_pred, y_true).item()
        
#         # Correlation metrics
#         metrics['pearson_log'] = pearsonr(y_true_log.numpy(), y_pred_log.numpy())[0]
#         metrics['spearman_log'] = spearmanr(y_true_log.numpy(), y_pred_log.numpy())[0]
#         metrics['pearson'] = pearsonr(y_true.numpy(), y_pred.numpy())[0]
#         metrics['spearman'] = spearmanr(y_true.numpy(), y_pred.numpy())[0]
        
#         # Range metrics
#         metrics['pred_min'] = float(y_pred.min().item())
#         metrics['pred_max'] = float(y_pred.max().item())
#         metrics['true_min'] = float(y_true.min().item())
#         metrics['true_max'] = float(y_true.max().item())
#         metrics['pred_min_log'] = float(y_pred_log.min().item())
#         metrics['pred_max_log'] = float(y_pred_log.max().item())
        
#         return metrics
    
#     def predict_full_matrix(self, split: str = 'test', return_log: bool = True) -> torch.Tensor:
#         """
#         Predict full social tie matrix for a split.
        
#         Args:
#             split: 'train', 'val', or 'test'
#             return_log: If True, return log-ties, else return exponentiated ties
        
#         Returns:
#             T_pred: Predicted social tie matrix
#         """
#         self.model.eval()
        
#         if split == 'train':
#             data = self.data_split.train
#         elif split == 'val':
#             data = self.data_split.val
#         elif split == 'test':
#             data = self.data_split.test
#         else:
#             raise ValueError(f"Unknown split: {split}")
        
#         N = data.num_nodes
        
#         with torch.no_grad():
#             # Predict for all source nodes
#             src_nodes = torch.arange(N, device=self.device)
#             log_T_pred = self.model(data, src_nodes)
            
#             if return_log:
#                 return log_T_pred.cpu()
#             else:
#                 T_pred = torch.exp(log_T_pred).clamp(0.0, 1.0)
#                 return T_pred.cpu()

class SocialTieTrainer:
    """Training and evaluation pipeline for SocialTieGNN."""
    
    def __init__(self, 
                  model: SocialTieGNN,
                  data_split: DataSplit,
                  ground_truth_ties: Dict[str, torch.Tensor],
                  device: torch.device = None,
                  verbose: bool = True):
        
        self.model = model
        self.data_split = data_split
        self.ground_truth = ground_truth_ties
        self.verbose = verbose
        
        # Set device
        self.device = device if device is not None else get_device()
        self.model = self.model.to(self.device)
        
        # Move data to device
        self.data_split.train = self.data_split.train.to(self.device)
        self.data_split.val = self.data_split.val.to(self.device)
        self.data_split.test = self.data_split.test.to(self.device)
        
        # Move ground truth to device
        for key in self.ground_truth:
            self.ground_truth[key] = self.ground_truth[key].to(self.device)
        
        # Generate training pairs
        self.train_pairs = self._generate_pairs('train')
        self.val_pairs = self._generate_pairs('val')
        self.test_pairs = self._generate_pairs('test')
        
        if verbose:
            print(f"SocialTieTrainer initialized:")
            print(f"  Device: {self.device}")
            print(f"  Training pairs: {len(self.train_pairs[0])}")
            print(f"  Validation pairs: {len(self.val_pairs[0])}")
            print(f"  Test pairs: {len(self.test_pairs[0])}")
    
    def _generate_pairs(self, split: str, max_pairs: int = 1000) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate (source, destination, ground_truth) pairs for training.
        """
        T = self.ground_truth[split]
        N = T.shape[0]
        
        # Generate random pairs
        n_pairs = min(max_pairs, N * N)
        
        # Create all possible pairs and sample
        all_pairs = torch.combinations(torch.arange(N, device=self.device), r=2)
        all_pairs = torch.cat([all_pairs, all_pairs.flip(1)], dim=0)  # Include both directions
        
        if len(all_pairs) > n_pairs:
            indices = torch.randperm(len(all_pairs), device=self.device)[:n_pairs]
            pairs = all_pairs[indices]
        else:
            pairs = all_pairs
            n_pairs = len(pairs)
        
        src_nodes = pairs[:, 0]
        dst_nodes = pairs[:, 1]
        
        # Get ground truth values
        y_true = T[src_nodes, dst_nodes]
        
        return src_nodes, dst_nodes, y_true
    
    def train(self, 
              epochs: int = 50,
              lr: float = 1e-3,
              batch_size: int = 64,
              patience: int = 10) -> Dict[str, List[float]]:
        """
        Train the SocialTieGNN model.
        
        Returns:
            history: Dictionary with training history
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-5)
        eps = 1e-12
        
        # Initialize tracking variables
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': [],
            'val_pearson': []
        }
        
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"Training SocialTieGNN")
            print(f"{'='*70}")
            print(f"Epochs: {epochs}, LR: {lr}, Batch size: {batch_size}")
            print(f"{'='*70}\n")
        
        for epoch in range(1, epochs + 1):
            # Training phase
            self.model.train()
            train_loss = 0.0
            n_batches = 0
            
            # Create batches
            n_train = len(self.train_pairs[0])
            indices = torch.randperm(n_train, device=self.device)
            
            for start in range(0, n_train, batch_size):
                batch_idx = indices[start:start + batch_size]
                
                src_batch = self.train_pairs[0][batch_idx]
                dst_batch = self.train_pairs[1][batch_idx]
                y_true_batch = self.train_pairs[2][batch_idx]
                
                # Forward pass
                H = self.model(self.data_split.train, src_batch)
                y_pred_batch = H[torch.arange(H.size(0), device=self.device), dst_batch].clamp(0.0, 1.0)
                
                # Log-space MSE loss
                loss = F.mse_loss(
                    torch.log(y_pred_batch.clamp_min(eps)),
                    torch.log(y_true_batch.clamp_min(eps))
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                
                train_loss += loss.item()
                n_batches += 1
            
            avg_train_loss = train_loss / max(1, n_batches)
            history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            if epoch % 5 == 0 or epoch == 1:
                val_metrics = self.evaluate(split='val', batch_size=batch_size)
                
                history['val_loss'].append(val_metrics['mse_log'])
                history['val_mae'].append(val_metrics['mae'])
                history['val_pearson'].append(val_metrics['pearson'])
                
                if self.verbose:
                    print(f"Epoch {epoch:3d} | "
                          f"Train Loss: {avg_train_loss:.4f} | "
                          f"Val MSE_log: {val_metrics['mse_log']:.4f} | "
                          f"Val Pearson: {val_metrics['pearson']:.3f}")
                
                # Early stopping check
                if val_metrics['mse_log'] < best_val_loss:
                    best_val_loss = val_metrics['mse_log']
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    if self.verbose:
                        print(f"\nEarly stopping at epoch {epoch}")
                    break
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            if self.verbose:
                print(f"\n✓ Restored best model (val_loss={best_val_loss:.4f})")
        
        return history
    
    def evaluate(self, 
                  split: str = 'test',
                  batch_size: int = 128) -> Dict[str, float]:
        """
        Evaluate model performance on a specific split.
        
        Args:
            split: 'train', 'val', or 'test'
            batch_size: Batch size for evaluation
        
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        self.model.eval()
        
        if split == 'train':
            data = self.data_split.train
            src_nodes, dst_nodes, y_true = self.train_pairs
        elif split == 'val':
            data = self.data_split.val
            src_nodes, dst_nodes, y_true = self.val_pairs
        elif split == 'test':
            data = self.data_split.test
            src_nodes, dst_nodes, y_true = self.test_pairs
        else:
            raise ValueError(f"Unknown split: {split}")
        
        eps = 1e-12
        y_pred_all = []
        
        with torch.no_grad():
            for start in range(0, len(src_nodes), batch_size):
                end = min(start + batch_size, len(src_nodes))
                
                src_batch = src_nodes[start:end]
                dst_batch = dst_nodes[start:end]
                y_true_batch = y_true[start:end]
                
                # Forward pass
                H = self.model(data, src_batch)
                y_pred_batch = H[torch.arange(H.size(0), device=self.device), dst_batch].clamp(0.0, 1.0)
                
                y_pred_all.append(y_pred_batch.cpu())
        
        y_pred = torch.cat(y_pred_all)
        y_true = y_true.cpu()
        
        # Compute metrics
        metrics = {}
        
        # Original space metrics
        metrics['mse'] = F.mse_loss(y_pred, y_true).item()
        metrics['mae'] = F.l1_loss(y_pred, y_true).item()
        
        # Log-space metrics
        log_pred = torch.log(y_pred.clamp_min(eps))
        log_true = torch.log(y_true.clamp_min(eps))
        metrics['mse_log'] = F.mse_loss(log_pred, log_true).item()
        metrics['mae_log'] = F.l1_loss(log_pred, log_true).item()
        
        # Correlation metrics
        metrics['pearson'] = pearsonr(y_true.numpy(), y_pred.numpy())[0]
        metrics['spearman'] = spearmanr(y_true.numpy(), y_pred.numpy())[0]
        metrics['pearson_log'] = pearsonr(log_true.numpy(), log_pred.numpy())[0]
        metrics['spearman_log'] = spearmanr(log_true.numpy(), log_pred.numpy())[0]
        
        # Range metrics
        metrics['pred_min'] = float(y_pred.min().item())
        metrics['pred_max'] = float(y_pred.max().item())
        metrics['true_min'] = float(y_true.min().item())
        metrics['true_max'] = float(y_true.max().item())
        
        return metrics
    
    def predict_full_matrix(self, split: str = 'test') -> torch.Tensor:
        """
        Predict full social tie matrix for a split.
        
        Args:
            split: 'train', 'val', or 'test'
        
        Returns:
            T_pred: Predicted social tie matrix
        """
        self.model.eval()
        
        if split == 'train':
            data = self.data_split.train
        elif split == 'val':
            data = self.data_split.val
        elif split == 'test':
            data = self.data_split.test
        else:
            raise ValueError(f"Unknown split: {split}")
        
        N = data.num_nodes
        
        with torch.no_grad():
            # Predict for all source nodes
            src_nodes = torch.arange(N, device=self.device)
            H = self.model(data, src_nodes)
            T_pred = H[:, :N].clamp(0.0, 1.0)
        
        return T_pred.cpu()

# ========================================================================
# SOCIAL TIE EVALUATOR
# ========================================================================

class SocialTieEvaluator:
    """Comprehensive evaluation and visualization for Social Tie GNN."""
    
    def __init__(self, 
                 trainer: SocialTieTrainer,
                 ground_truth_ties: Dict[str, torch.Tensor],
                 output_dir: str = "figures"):
        
        self.trainer = trainer
        self.ground_truth = ground_truth_ties
        self.output_dir = output_dir
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_training_history(self, history: Dict[str, List[float]]):
        """Plot training history curves."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        axes[0].plot(history['train_loss'], label='Train', linewidth=2)
        val_epochs = np.linspace(0, len(history['train_loss'])-1, len(history['val_loss']))
        axes[0].plot(val_epochs, history['val_loss'], label='Validation', linewidth=2, marker='o')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Log-Space MSE')
        axes[0].set_title('Training Loss', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Pearson correlation plot
        axes[1].plot(val_epochs, history['val_pearson'], linewidth=2, color='green', marker='o')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Pearson Correlation')
        axes[1].set_title('Validation Correlation', fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, "training_curves.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved training curves: {save_path}")
        plt.show()
    
    def plot_matrix_comparison(self, split: str = 'test', max_nodes: int = 50):
        """
        Compare ground truth vs predicted social tie matrices.
        """
        # Get predictions
        T_pred = self.trainer.predict_full_matrix(split)
        T_true = self.ground_truth[split].cpu()
        
        # Limit size for visualization
        K = min(max_nodes, T_true.shape[0])
        T_true = T_true[:K, :K]
        T_pred = T_pred[:K, :K]
        
        # Compute errors
        error = T_pred - T_true
        
        # Log-space
        eps = 1e-12
        log_T_true = torch.log(T_true.clamp_min(eps))
        log_T_pred = torch.log(T_pred.clamp_min(eps))
        log_error = log_T_pred - log_T_true
        
        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original space
        titles = ['Ground Truth', 'Predicted', 'Error']
        matrices = [T_true, T_pred, error]
        vmaxs = [1.0, 1.0, 0.3]
        cmaps = ['viridis', 'viridis', 'RdBu_r']
        
        for i in range(3):
            im = axes[0, i].imshow(matrices[i].numpy(), 
                                  cmap=cmaps[i], 
                                  aspect='auto',
                                  vmin=-vmaxs[i] if i == 2 else 0,
                                  vmax=vmaxs[i])
            axes[0, i].set_title(f'Original Space: {titles[i]}', fontweight='bold')
            axes[0, i].set_xlabel('Source j')
            axes[0, i].set_ylabel('Target i')
            plt.colorbar(im, ax=axes[0, i], fraction=0.046)
        
        # Log space
        log_titles = ['Log Ground Truth', 'Log Predicted', 'Log Error']
        log_matrices = [log_T_true, log_T_pred, log_error]
        
        for i in range(3):
            im = axes[1, i].imshow(log_matrices[i].numpy(), 
                                  cmap='RdBu_r', 
                                  aspect='auto')
            axes[1, i].set_title(f'Log Space: {log_titles[i]}', fontweight='bold')
            axes[1, i].set_xlabel('Source j')
            axes[1, i].set_ylabel('Target i')
            plt.colorbar(im, ax=axes[1, i], fraction=0.046)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"matrix_comparison_{split}.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved matrix comparison: {save_path}")
        plt.show()
    
    def plot_scatter_analysis(self, split: str = 'test'):
        """Create scatter plots comparing predictions vs ground truth."""
        # Get predictions
        T_pred = self.trainer.predict_full_matrix(split)
        T_true = self.ground_truth[split].cpu()
        
        # Flatten matrices (excluding diagonal)
        N = T_true.shape[0]
        mask = ~torch.eye(N, dtype=torch.bool)
        y_true = T_true[mask].flatten()
        y_pred = T_pred[mask].flatten()
        
        # Limit number of points for clarity
        max_points = 10000
        if len(y_true) > max_points:
            indices = torch.randperm(len(y_true))[:max_points]
            y_true = y_true[indices]
            y_pred = y_pred[indices]
        
        # Log-space
        eps = 1e-12
        log_y_true = torch.log(y_true.clamp_min(eps))
        log_y_pred = torch.log(y_pred.clamp_min(eps))
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original space
        axes[0].scatter(y_true.numpy(), y_pred.numpy(), alpha=0.5, s=30)
        axes[0].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect')
        axes[0].set_xlabel('True $t_{ij}$')
        axes[0].set_ylabel('Predicted $\\hat{t}_{ij}$')
        axes[0].set_title(f'{split.upper()}: Original Space', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Log space
        axes[1].scatter(log_y_true.numpy(), log_y_pred.numpy(), alpha=0.5, s=30, color='green')
        min_val = min(log_y_true.min().item(), log_y_pred.min().item())
        max_val = 0
        axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
        axes[1].set_xlabel('True $\\log(t_{ij})$')
        axes[1].set_ylabel('Predicted $\\log(\\hat{t}_{ij})$')
        axes[1].set_title(f'{split.upper()}: Log-Space', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"scatter_analysis_{split}.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved scatter analysis: {save_path}")
        plt.show()
    
    def generate_comprehensive_report(self, metrics: Dict[str, Dict[str, float]]):
        """
        Generate a comprehensive text report of evaluation metrics.
        
        Args:
            metrics: Dictionary with keys 'train', 'val', 'test' containing metric dictionaries
        """
        report_lines = []
        report_lines.append("="*70)
        report_lines.append("SOCIAL TIE GNN - COMPREHENSIVE EVALUATION REPORT")
        report_lines.append("="*70)
        
        for split_name, split_metrics in metrics.items():
            report_lines.append(f"\n{split_name.upper()} SPLIT:")
            report_lines.append("-"*40)
            
            report_lines.append("Original Space:")
            report_lines.append(f"  MSE:      {split_metrics['mse']:.6f}")
            report_lines.append(f"  MAE:      {split_metrics['mae']:.6f}")
            report_lines.append(f"  Pearson:  {split_metrics['pearson']:.6f}")
            report_lines.append(f"  Spearman: {split_metrics['spearman']:.6f}")
            
            report_lines.append("\nLog Space:")
            report_lines.append(f"  MSE:      {split_metrics['mse_log']:.6f}")
            report_lines.append(f"  MAE:      {split_metrics['mae_log']:.6f}")
            report_lines.append(f"  Pearson:  {split_metrics['pearson_log']:.6f}")
            report_lines.append(f"  Spearman: {split_metrics['spearman_log']:.6f}")
            
            report_lines.append(f"\nRange:")
            report_lines.append(f"  True: [{split_metrics['true_min']:.3f}, {split_metrics['true_max']:.3f}]")
            report_lines.append(f"  Pred: [{split_metrics['pred_min']:.3f}, {split_metrics['pred_max']:.3f}]")
        
        report = "\n".join(report_lines)
        
        # Save to file
        report_path = os.path.join(self.output_dir, "evaluation_report.txt")
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"✓ Saved evaluation report: {report_path}")
        print("\n" + report)

# ========================================================================
# MAIN PIPELINE FUNCTION
# ========================================================================

def run_social_tie_experiment(
    data_split: DataSplit,
    ground_truth_method: str = 'spectral',
    max_hops: int = 4,
    hidden_dim: int = 64,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: torch.device = None,
    output_dir: str = "figures",
    verbose: bool = True
) -> Dict:
    """
    Complete pipeline for social tie learning and evaluation.
    
    Args:
        data_split: Train/val/test data splits
        ground_truth_method: Method for computing ground truth ties
        max_hops: Maximum propagation steps
        hidden_dim: Hidden dimension for GNN
        epochs: Training epochs
        lr: Learning rate
        batch_size: Batch size
        device: Computation device
        output_dir: Directory for saving outputs
        verbose: Print progress information
    
    Returns:
        results: Dictionary containing all results and metrics
    """
    # Set device
    if device is None:
        device = get_device()
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"SOCIAL TIE EXPERIMENT")
        print(f"{'='*70}")
        print(f"Device: {device}")
        print(f"Ground truth method: {ground_truth_method}")
        print(f"Max hops: {max_hops}")
        print(f"Output directory: {output_dir}")
        print(f"{'='*70}\n")
    
    # 1. Compute ground truth social ties
    if verbose:
        print("Step 1: Computing ground truth social ties...")
    
    tie_computer = SocialTieComputer(
        data=data_split.train,
        method=ground_truth_method,
        max_hops=max_hops,
        device=device,
        verbose=verbose
    )
    
    ground_truth_ties = tie_computer.compute_for_split(data_split)
    
    # 2. Initialize model
    if verbose:
        print("\nStep 2: Initializing SocialTieGNN model...")
    
    model = SocialTieGNN(steps=max_hops, hidden_edge=hidden_dim)
    
    # 3. Initialize trainer
    if verbose:
        print("\nStep 3: Initializing trainer...")
    
    trainer = SocialTieTrainer(
        model=model,
        data_split=data_split,
        ground_truth_ties=ground_truth_ties,
        device=device,
        verbose=verbose
    )
    
    # 4. Train model
    if verbose:
        print("\nStep 4: Training model...")
    
    history = trainer.train(
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        patience=10
    )
    
    # 5. Evaluate on all splits
    if verbose:
        print("\nStep 5: Evaluating model...")
    
    metrics = {}
    for split_name in ['train', 'val', 'test']:
        metrics[split_name] = trainer.evaluate(split=split_name, batch_size=batch_size)
    
    # 6. Generate visualizations and report
    if verbose:
        print("\nStep 6: Generating visualizations and report...")
    
    evaluator = SocialTieEvaluator(
        trainer=trainer,
        ground_truth_ties=ground_truth_ties,
        output_dir=output_dir
    )
    
    # Plot training history
    evaluator.plot_training_history(history)
    
    # Plot matrix comparisons
    for split_name in ['train', 'val', 'test']:
        evaluator.plot_matrix_comparison(split=split_name, max_nodes=50)
    
    # Plot scatter analysis
    evaluator.plot_scatter_analysis(split='test')
    
    # Generate comprehensive report
    evaluator.generate_comprehensive_report(metrics)
    
    # 7. Return results
    results = {
        'model': trainer.model,
        'trainer': trainer,
        'evaluator': evaluator,
        'history': history,
        'metrics': metrics,
        'ground_truth_ties': ground_truth_ties
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT COMPLETE!")
        print(f"{'='*70}")
    
    return results

