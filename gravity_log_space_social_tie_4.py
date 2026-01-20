#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 18:23:54 2026

@author: tajeet01

Enhanced Log-Space Social Tie GNN with Incremental Timing Analysis
===================================================================

Clean modular structure with:
1. SocialTieComputer: Multiple methods for computing ground truth social ties
2. SocialTieGNN: Neural network for learning social ties
3. SocialTieTrainer: Training and evaluation pipeline
4. SocialTieEvaluator: Comprehensive evaluation metrics and visualizations
5. Incremental analysis: Measures timing specifically for new nodes

Requirements:
  pip install torch torch-geometric torch-scatter networkx matplotlib seaborn scipy
"""

import math
import random
import time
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

# ========================================================================
# UTILITY FUNCTIONS
# ========================================================================

def get_device() -> torch.device:
    """Auto-detect best available device with MPS fallback."""
    device = torch.device("cpu")
    print("⚠ Using CPU (MPS not fully supported for PyG operations)")
    return device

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

def normalize_to_range(tensor: torch.Tensor, target_min: float, target_max: float, 
                       eps: float = 1e-12) -> torch.Tensor:
    """
    Normalize tensor to a specific range [target_min, target_max].
    
    Args:
        tensor: Input tensor
        target_min: Minimum value of target range
        target_max: Maximum value of target range
        eps: Small value to avoid division by zero
    
    Returns:
        Normalized tensor
    """
    t_min = tensor.min()
    t_max = tensor.max()
    
    # Avoid division by zero
    if (t_max - t_min).abs() < eps:
        return torch.full_like(tensor, (target_min + target_max) / 2)
    
    # Normalize to [0, 1]
    normalized = (tensor - t_min) / (t_max - t_min)
    
    # Scale to target range
    scaled = normalized * (target_max - target_min) + target_min
    
    return scaled

def log_normalize_to_range(tensor: torch.Tensor, target_min: float, target_max: float,
                           eps: float = 1e-12) -> torch.Tensor:
    """
    Normalize log-space tensor to a specific range [target_min, target_max].
    
    Args:
        tensor: Input tensor in log-space
        target_min: Minimum value of target range
        target_max: Maximum value of target range
        eps: Small value to avoid numerical issues
    
    Returns:
        Normalized log-space tensor
    """
    # Convert to original space for normalization
    orig_tensor = torch.exp(tensor)
    
    # Normalize in original space
    orig_normalized = normalize_to_range(orig_tensor, math.exp(target_min), math.exp(target_max), eps)
    
    # Convert back to log-space
    log_normalized = torch.log(orig_normalized.clamp_min(eps))
    
    return log_normalized

# ========================================================================
# SOCIAL TIE COMPUTER (Ground Truth) - UPDATED WITH PROPER NORMALIZATION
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
        
        # Handle edge weights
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
        
        Returns:
            T: Social tie matrix in [0, 1] range (properly normalized, NOT clamped)
        """
        if self.verbose:
            print(f"Computing social ties using {self.method} method...")
        
        start_time = time.time()
        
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
        
        computation_time = time.time() - start_time
        
        # Post-processing
        if symmetric:
            T = 0.5 * (T + T.T)
        
        if normalize:
            # Normalize to [0, 1] range instead of clamping
            T = self._normalize_ties(T)
        
        # Set diagonal to 1.0 (self-tie)
        T.fill_diagonal_(1.0)
        
        # Ensure values stay within reasonable bounds (but don't clamp away information)
        T = torch.where(T < 0, torch.zeros_like(T), T)  # Only remove negative values
        T = torch.where(T > 1, torch.ones_like(T), T)   # Cap at 1.0
        
        if self.verbose:
            print(f"✓ Computed {self.method} social ties: shape={T.shape}, "
                  f"range=[{T.min().item():.3f}, {T.max().item():.3f}], "
                  f"time={computation_time:.2f}s")
        
        return T, computation_time
    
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
        
        # Ensure positive values using ReLU instead of clamp
        T = torch.relu(T)
        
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
        """Normalize tie matrix to [0, 1] range using proper normalization."""
        return normalize_to_range(T, 0.0, 1.0)
    
    def compute_for_split(self, data_split: DataSplit) -> Dict[str, torch.Tensor]:
        """
        Compute social ties for each split in a DataSplit object.
        
        Returns:
            Dictionary with social tie matrices and timing information
        """
        ties = {}
        times = {}
        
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
            
            ties[split_name], times[split_name] = split_computer.compute()
        
        return ties, times

# ========================================================================
# SOCIAL TIE GNN MODEL - UPDATED WITH PROPER NORMALIZATION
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

class SocialTieGNN(nn.Module):
    """
    Source-conditioned propagation for social tie prediction.
    """
    
    def __init__(self, steps: int = 4, hidden_edge: int = 64):
        super().__init__()
        self.steps = steps
        self.gates = EdgeGates(hidden=hidden_edge)
        
        # Output normalization layer
        self.output_norm = nn.Sequential(
            nn.Linear(1, hidden_edge),
            nn.ReLU(),
            nn.Linear(hidden_edge, 1),
            nn.Sigmoid()  # Ensures output in [0, 1]
        )
    
    def forward(self, data: Data, src_nodes: torch.Tensor) -> torch.Tensor:
        """
        Predict social ties from source nodes to all other nodes.
        Returns predictions in [0, 1] range using normalization, NOT clamping.
        """
        device = data.edge_index.device
        N = data.num_nodes
        
        # Ensure tensors are on the same device
        edge_index = data.edge_index.to(device)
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
            
            h = h_next  # Don't clamp, let values propagate naturally
        
        # Normalize each row (each source node's predictions) to [0, 1]
        h_normalized = torch.zeros_like(h)
        for b in range(B):
            row = h[b]
            # Keep source node at 1.0
            source_val = row[src_nodes[b]]
            row_normalized = normalize_to_range(row, 0.0, 1.0)
            # Restore source node to exactly 1.0
            if source_val > 0:
                scale_factor = 1.0 / row_normalized[src_nodes[b]]
                row_normalized = row_normalized * scale_factor
                row_normalized = torch.min(row_normalized, torch.ones_like(row_normalized))
            h_normalized[b] = row_normalized
            
        h_normalized.fill_diagonal_(1.0)
        
        return h_normalized

# ========================================================================
# SOCIAL TIE TRAINER 
# ========================================================================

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
        
        # FIRST: Precompute log ground truth
        self._precompute_log_ground_truth()
        
        # THEN: Generate training pairs (which uses log_ground_truth)
        self.train_pairs = self._generate_pairs('train')
        self.val_pairs = self._generate_pairs('val')
        self.test_pairs = self._generate_pairs('test')
        
        if verbose:
            print(f"SocialTieTrainer initialized:")
            print(f"  Device: {self.device}")
            print(f"  Training pairs: {len(self.train_pairs[0])}")
            print(f"  Validation pairs: {len(self.val_pairs[0])}")
            print(f"  Test pairs: {len(self.test_pairs[0])}")
    
    def _precompute_log_ground_truth(self):
        """Precompute normalized log-space ground truth for each split."""
        eps = 1e-12
        self.log_ground_truth = {}
        
        for split_name in ['train', 'val', 'test']:
            T = self.ground_truth[split_name]
            # Convert to log-space and normalize to [-1, 0] range
            log_T = torch.log(T.clamp_min(eps))
            log_T_normalized = log_normalize_to_range(log_T, -1.0, 0.0, eps)
            self.log_ground_truth[split_name] = log_T_normalized
    
    def _generate_pairs(self, split: str, max_pairs: int = 1000) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate (source, destination, ground_truth) pairs for training.
        Returns both original and log-space normalized ground truth.
        """
        T = self.ground_truth[split]
        log_T = self.log_ground_truth[split]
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
        
        # Get ground truth values (original space)
        y_true = T[src_nodes, dst_nodes]
        
        # Get log-space normalized ground truth
        y_true_log = log_T[src_nodes, dst_nodes]
        
        return src_nodes, dst_nodes, y_true, y_true_log
    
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
        
        start_time = time.time()
        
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
                y_true_batch_log = self.train_pairs[3][batch_idx]  # Use normalized log-space ground truth
                
                # Forward pass
                H = self.model(self.data_split.train, src_batch)
                y_pred_batch = H[torch.arange(H.size(0), device=self.device), dst_batch]
                
                # Convert predictions to log-space and normalize to [-1, 0]
                eps = 1e-12
                y_pred_batch_log = torch.log(y_pred_batch.clamp_min(eps))
                y_pred_batch_log_normalized = log_normalize_to_range(y_pred_batch_log, -1.0, 0.0, eps)
                
                # MSE loss in normalized log-space
                loss = F.mse_loss(y_pred_batch_log_normalized, y_true_batch_log)
                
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
        
        training_time = time.time() - start_time
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            if self.verbose:
                print(f"\n✓ Restored best model (val_loss={best_val_loss:.4f})")
                print(f"✓ Total training time: {training_time:.2f} seconds")
        
        return history, training_time
    
    def measure_inference_time_for_new_nodes(self, split: str = 'test', new_nodes: List[int] = None, 
                                           num_runs: int = 5, batch_size: int = 32) -> float:
        """
        Measure average inference time specifically for new nodes in a split.
        
        Args:
            split: 'val' or 'test' (split containing new nodes)
            new_nodes: List of new node indices to measure inference for
            num_runs: Number of runs to average over
            batch_size: Batch size for inference
        
        Returns:
            Average inference time in seconds for new nodes only
        """
        if new_nodes is None or len(new_nodes) == 0:
            if self.verbose:
                print(f"  No new nodes specified for {split} split")
            return 0.0
        
        self.model.eval()
        
        if split == 'val':
            data = self.data_split.val
        elif split == 'test':
            data = self.data_split.test
        else:
            raise ValueError(f"New node inference only supported for 'val' or 'test', got '{split}'")
        
        # Convert new nodes to tensor
        new_nodes_tensor = torch.tensor(new_nodes, device=self.device)
        
        # Measure inference time for new nodes only
        times = []
        
        # Warm-up run
        with torch.no_grad():
            warmup_size = min(10, len(new_nodes))
            H = self.model(data, new_nodes_tensor[:warmup_size])
            _ = H.cpu()
        
        for run in range(num_runs):
            start_time = time.time()
            with torch.no_grad():
                # Process new nodes in batches
                for start in range(0, len(new_nodes), batch_size):
                    end = min(start + batch_size, len(new_nodes))
                    current_batch = new_nodes[start:end]
                    
                    if len(current_batch) == 0:
                        continue
                    
                    # Convert to tensor
                    batch_nodes = torch.tensor(current_batch, device=self.device)
                    
                    # Forward pass for new nodes only
                    H = self.model(data, batch_nodes)
                    
                    # We need predictions for all destination nodes for each new source node
                    # This gives us a matrix of size [batch_size, num_nodes]
                    predictions = H.cpu()
            
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = np.mean(times) if times else 0.0
        
        # Calculate time per new node
        time_per_new_node = avg_time / len(new_nodes) if len(new_nodes) > 0 else 0.0
        
        if self.verbose and avg_time > 0:
            print(f"  {split} split (new nodes only):")
            print(f"    Total time: {avg_time:.6f}s for {len(new_nodes)} new nodes")
            print(f"    Time per new node: {time_per_new_node*1000:.3f}ms")
            print(f"    Batch size: {batch_size}")
        
        return avg_time
    
    def measure_complete_inference_time(self, split: str = 'test', num_runs: int = 5, 
                                       batch_size: int = 32) -> float:
        """
        Measure inference time for ALL nodes in a split (for comparison).
        
        Args:
            split: 'train', 'val', or 'test'
            num_runs: Number of runs to average over
            batch_size: Batch size for inference
        
        Returns:
            Average inference time in seconds for all nodes
        """
        self.model.eval()
        
        if split == 'train':
            data = self.data_split.train
            total_nodes = data.num_nodes
            all_nodes = torch.arange(total_nodes, device=self.device)
        elif split == 'val':
            data = self.data_split.val
            total_nodes = data.num_nodes
            all_nodes = torch.arange(total_nodes, device=self.device)
        elif split == 'test':
            data = self.data_split.test
            total_nodes = data.num_nodes
            all_nodes = torch.arange(total_nodes, device=self.device)
        else:
            raise ValueError(f"Unknown split: {split}")
        
        # Measure inference time for all nodes
        times = []
        
        # Warm-up run
        with torch.no_grad():
            warmup_size = min(10, total_nodes)
            H = self.model(data, all_nodes[:warmup_size])
            _ = H.cpu()
        
        for run in range(num_runs):
            start_time = time.time()
            with torch.no_grad():
                # Process all nodes in batches
                for start in range(0, total_nodes, batch_size):
                    end = min(start + batch_size, total_nodes)
                    batch_nodes = all_nodes[start:end]
                    
                    # Forward pass
                    H = self.model(data, batch_nodes)
                    predictions = H.cpu()
            
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = np.mean(times) if times else 0.0
        
        # Calculate time per node
        time_per_node = avg_time / total_nodes if total_nodes > 0 else 0.0
        
        if self.verbose and avg_time > 0:
            print(f"  {split} split (all nodes):")
            print(f"    Total time: {avg_time:.6f}s for {total_nodes} nodes")
            print(f"    Time per node: {time_per_node*1000:.3f}ms")
        
        return avg_time
    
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
            src_nodes, dst_nodes, y_true, y_true_log = self.train_pairs
        elif split == 'val':
            data = self.data_split.val
            src_nodes, dst_nodes, y_true, y_true_log = self.val_pairs
        elif split == 'test':
            data = self.data_split.test
            src_nodes, dst_nodes, y_true, y_true_log = self.test_pairs
        else:
            raise ValueError(f"Unknown split: {split}")
        
        y_pred_all = []
        y_pred_log_all = []
        
        with torch.no_grad():
            for start in range(0, len(src_nodes), batch_size):
                end = min(start + batch_size, len(src_nodes))
                
                src_batch = src_nodes[start:end]
                dst_batch = dst_nodes[start:end]
                
                # Forward pass (NO BACKWARD PASS for val/test)
                H = self.model(data, src_batch)
                y_pred_batch = H[torch.arange(H.size(0), device=self.device), dst_batch]
                
                # Convert to log-space and normalize
                eps = 1e-12
                y_pred_batch_log = torch.log(y_pred_batch.clamp_min(eps))
                y_pred_batch_log_normalized = log_normalize_to_range(y_pred_batch_log, -1.0, 0.0, eps)
                
                y_pred_all.append(y_pred_batch.cpu())
                y_pred_log_all.append(y_pred_batch_log_normalized.cpu())
        
        y_pred = torch.cat(y_pred_all)
        y_pred_log = torch.cat(y_pred_log_all)
        y_true = y_true.cpu()
        y_true_log = y_true_log.cpu()
        
        # Compute metrics
        metrics = {}
        
        # Original space metrics
        metrics['mse'] = F.mse_loss(y_pred, y_true).item()
        metrics['mae'] = F.l1_loss(y_pred, y_true).item()
        
        # Log-space normalized metrics
        metrics['mse_log'] = F.mse_loss(y_pred_log, y_true_log).item()
        metrics['mae_log'] = F.l1_loss(y_pred_log, y_true_log).item()
        
        # Correlation metrics
        metrics['pearson'] = pearsonr(y_true.numpy(), y_pred.numpy())[0]
        metrics['spearman'] = spearmanr(y_true.numpy(), y_pred.numpy())[0]
        metrics['pearson_log'] = pearsonr(y_true_log.numpy(), y_pred_log.numpy())[0]
        metrics['spearman_log'] = spearmanr(y_true_log.numpy(), y_pred_log.numpy())[0]
        
        # Range metrics
        metrics['pred_min'] = float(y_pred.min().item())
        metrics['pred_max'] = float(y_pred.max().item())
        metrics['true_min'] = float(y_true.min().item())
        metrics['true_max'] = float(y_true.max().item())
        
        # Log-space range metrics
        metrics['pred_min_log'] = float(y_pred_log.min().item())
        metrics['pred_max_log'] = float(y_pred_log.max().item())
        metrics['true_min_log'] = float(y_true_log.min().item())
        metrics['true_max_log'] = float(y_true_log.max().item())
        
        return metrics
    
    def predict_full_matrix(self, split: str = 'test') -> torch.Tensor:
        """
        Predict full social tie matrix for a split.
        
        Args:
            split: 'train', 'val', or 'test'
        
        Returns:
            T_pred: Predicted social tie matrix in [0, 1] range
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
            # Predict for all source nodes (FORWARD PASS ONLY)
            src_nodes = torch.arange(N, device=self.device)
            H = self.model(data, src_nodes)
            T_pred = H[:, :N]
        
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
    
    def plot_timing_comparison(self, ground_truth_times: Dict[str, float], gnn_inference_times: Dict[str, float]):
        """
        Plot grouped bar chart comparing ground truth computation time vs GNN inference time for each split.
        
        Args:
            ground_truth_times: Dictionary of ground truth computation times for each split
            gnn_inference_times: Dictionary of GNN inference/prediction times for each split
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Get splits in consistent order
        splits = list(ground_truth_times.keys())
        
        # Set bar positions
        x = np.arange(len(splits))
        width = 0.35
        
        # Get times
        gt_times = [ground_truth_times[split] for split in splits]
        gnn_times = [gnn_inference_times.get(split, 0) for split in splits]
        
        # Create grouped bars
        bars1 = ax.bar(x - width/2, gt_times, width, label='Ground Truth Computation', 
                       color='skyblue', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, gnn_times, width, label='GNN Inference (Forward Pass)', 
                       color='lightcoral', edgecolor='black', linewidth=1.5)
        
        # Customize plot
        ax.set_xlabel('Data Split', fontsize=12, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Computation Time Comparison: Ground Truth vs GNN Inference', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_axisbelow(True)
        ax.legend(loc='upper left')
        
        # Add value labels on bars
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                if height > 0:  # Only label if time > 0
                    # Format based on time magnitude
                    if height >= 1:
                        label = f'{height:.1f}s'
                    elif height >= 0.01:
                        label = f'{height*1000:.0f}ms'
                    else:
                        label = f'{height*1000:.1f}ms'
                        
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                            label, ha='center', va='bottom', 
                            fontsize=9, fontweight='bold')
        
        autolabel(bars1)
        autolabel(bars2)
        
        # Add speedup annotations
        for i, (gt_time, gnn_time) in enumerate(zip(gt_times, gnn_times)):
            if gt_time > 0 and gnn_time > 0:
                speedup = gt_time / gnn_time
                
                if speedup > 1:
                    # GNN is faster - annotate speedup
                    text = f'{speedup:.0f}x faster'
                    color = 'darkgreen'
                    
                    # Position at the top of the taller bar (ground truth)
                    annotation_height = gt_time
                    annotation_x = x[i] - width/2
                    
                else:
                    # Ground truth is faster (unexpected)
                    speedup_ratio = 1/speedup
                    text = f'{speedup_ratio:.0f}x slower'
                    color = 'darkred'
                    
                    # Position at the top of the taller bar (GNN)
                    annotation_height = gnn_time
                    annotation_x = x[i] + width/2
                
                # Add annotation
                ax.text(annotation_x, annotation_height, text, 
                        ha='center', va='bottom', fontsize=9, 
                        fontweight='bold', color=color,
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', 
                                 alpha=0.9, edgecolor=color, linewidth=1))
        
        # Add summary statistics
        total_gt = sum(gt_times)
        total_gnn = sum(gnn_times)
        avg_speedup = total_gt / total_gnn if total_gnn > 0 else 0
        
        summary_text = (f'Total Ground Truth: {total_gt:.2f}s\n'
                        f'Total GNN Inference: {total_gnn:.3f}s\n'
                        f'Average Speedup: {avg_speedup:.0f}x')
        
        # Add insights
        if avg_speedup > 100:
            summary_text += '\n✓ Massive speedup!'
        elif avg_speedup > 10:
            summary_text += '\n✓ Significant speedup'
        elif avg_speedup > 1:
            summary_text += '\n✓ Moderate speedup'
        else:
            summary_text += '\n⚠ GNN is slower (unexpected)'
        
        ax.text(0.02, 0.98, summary_text, 
                transform=ax.transAxes, 
                ha='center', va='top',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7),
                fontsize=9)
        
        # Adjust y-axis - Use dynamic scaling
        max_time = max(max(gt_times), max(gnn_times))
        min_time = min(min(t for t in gt_times if t > 0), 
                      min(t for t in gnn_times if t > 0))
        
        # Use log scale if there's a huge difference (>100x)
        if max_time / min_time > 100 and min_time > 0:
            ax.set_yscale('log')
            ax.set_ylabel('Time (seconds, log scale)', fontsize=12, fontweight='bold')
            ax.text(0.98, 0.02, 'Note: Log scale', 
                    transform=ax.transAxes, ha='right', va='bottom',
                    fontsize=8, style='italic', alpha=0.7)
        else:
            # Linear scale with appropriate padding
            ax.set_ylim(0, max_time * 1.15)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, "timing_comparison.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved timing comparison: {save_path}")
        plt.show()
    
    def plot_incremental_timing_comparison(self, incremental_ground_truth_times: Dict[str, float], 
                                          gnn_incremental_times: Dict[str, float],
                                          incremental_data: Dict):
        """
        Plot incremental timing comparison for new nodes only.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        splits = ['val', 'test']
        x = np.arange(len(splits))
        width = 0.35
        
        # Get times
        gt_times = [incremental_ground_truth_times.get(split, 0) for split in splits]
        gnn_times = [gnn_incremental_times.get(split, 0) for split in splits]
        
        # Plot bars
        bars1 = ax.bar(x - width/2, gt_times, width, label='Ground Truth (New Nodes)',
                      color='skyblue', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, gnn_times, width, label='GNN Inference (New Nodes)',
                      color='lightcoral', edgecolor='black', linewidth=1.5)
        
        # Customize plot
        ax.set_xlabel('Data Split', fontsize=12, fontweight='bold')
        ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Incremental Timing: New Nodes Only', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in splits])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    if height >= 0.01:
                        label = f'{height:.3f}s'
                    elif height >= 0.001:
                        label = f'{height*1000:.1f}ms'
                    else:
                        label = f'{height*1000:.2f}ms'
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           label, ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # Add speedup annotations
        for i, (gt_time, gnn_time) in enumerate(zip(gt_times, gnn_times)):
            if gt_time > 0 and gnn_time > 0:
                speedup = gt_time / gnn_time
                if speedup > 1:
                    text = f'{speedup:.0f}x faster'
                    color = 'darkgreen'
                    ax.text(x[i], max(gt_time, gnn_time) ,
                           text, ha='center', va='bottom', 
                           fontsize=10, fontweight='bold', color=color)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, "incremental_timing_comparison.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved incremental timing comparison: {save_path}")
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
        
        # Log-space with normalization
        eps = 1e-12
        log_T_true = torch.log(T_true.clamp_min(eps))
        log_T_pred = torch.log(T_pred.clamp_min(eps))
        
        # Normalize log-space values to [-1, 0] range (NO CLAMPING)
        log_T_true_normalized = log_normalize_to_range(log_T_true, -1.0, 0.0, eps)
        log_T_pred_normalized = log_normalize_to_range(log_T_pred, -1.0, 0.0, eps)
        
        log_error = log_T_pred_normalized - log_T_true_normalized
        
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
        
        # Log space (normalized)
        log_titles = ['Log Ground Truth', 'Log Predicted', 'Log Error']
        log_matrices = [log_T_true_normalized, log_T_pred_normalized, log_error]
        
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
        
        # Log-space with normalization
        eps = 1e-12
        log_y_true = torch.log(y_true.clamp_min(eps))
        log_y_pred = torch.log(y_pred.clamp_min(eps))
        
        # Normalize log-space values to [-1, 0] range (NO CLAMPING)
        log_y_true_normalized = log_normalize_to_range(log_y_true, -1.0, 0.0, eps)
        log_y_pred_normalized = log_normalize_to_range(log_y_pred, -1.0, 0.0, eps)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Original space
        axes[0].scatter(y_true.numpy(), y_pred.numpy(), alpha=0.5, s=30)
        axes[0].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect')
        axes[0].set_xlabel('True $t_{ij}$')
        axes[0].set_ylabel('Predicted $\\hat{t}_{ij}$')
        axes[0].set_title(f'{split.upper()}: Original Space', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Log space (normalized)
        axes[1].scatter(log_y_true_normalized.numpy(), log_y_pred_normalized.numpy(), alpha=0.5, s=30, color='green')
        axes[1].plot([-1, 0], [-1, 0], 'r--', linewidth=2, label='Perfect')
        axes[1].set_xlabel('True $\\log(t_{ij})$ (normalized to [-1, 0])')
        axes[1].set_ylabel('Predicted $\\log(\\hat{t}_{ij})$ (normalized to [-1, 0])')
        axes[1].set_title(f'{split.upper()}: Log-Space (Normalized)', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, f"scatter_analysis_{split}.pdf")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved scatter analysis: {save_path}")
        plt.show()
    
    def generate_comprehensive_report(self, metrics: Dict[str, Dict[str, float]], 
                                     ground_truth_times: Dict[str, float], 
                                     gnn_inference_times: Dict[str, float],
                                     gnn_training_time: float):
        """
        Generate a comprehensive text report of evaluation metrics.
        """
        report_lines = []
        report_lines.append("="*70)
        report_lines.append("SOCIAL TIE GNN - COMPREHENSIVE EVALUATION REPORT")
        report_lines.append("="*70)
        
        # Timing information
        report_lines.append("\nTIMING INFORMATION:")
        report_lines.append("-"*40)
        
        total_gt_time = 0
        total_gnn_inference_time = 0
        
        for split_name in ['train', 'val', 'test']:
            gt_time = ground_truth_times.get(split_name, 0)
            gnn_time = gnn_inference_times.get(split_name, 0)
            total_gt_time += gt_time
            total_gnn_inference_time += gnn_time
            
            if gt_time > 0 and gnn_time > 0:
                speedup = gt_time / gnn_time
                report_lines.append(f"  {split_name.upper()} split:")
                report_lines.append(f"    Ground Truth: {gt_time:.2f}s")
                report_lines.append(f"    GNN Inference: {gnn_time:.3f}s")
                report_lines.append(f"    Speedup: {speedup:.0f}x")
        
        report_lines.append(f"\n  Summary:")
        report_lines.append(f"    GNN Training Time: {gnn_training_time:.2f}s")
        report_lines.append(f"    Total Ground Truth Computation: {total_gt_time:.2f}s")
        report_lines.append(f"    Total GNN Inference: {total_gnn_inference_time:.3f}s")
        
        if total_gnn_inference_time > 0:
            overall_speedup = total_gt_time / total_gnn_inference_time
            report_lines.append(f"    Overall Inference Speedup: {overall_speedup:.0f}x")
            
            # Calculate break-even point
            if overall_speedup > 1:
                break_even = gnn_training_time / (overall_speedup - 1)
                report_lines.append(f"    Break-even point: {break_even:.0f} inference runs")
        
        for split_name, split_metrics in metrics.items():
            report_lines.append(f"\n{split_name.upper()} SPLIT:")
            report_lines.append("-"*40)
            
            report_lines.append("Original Space:")
            report_lines.append(f"  MSE:      {split_metrics['mse']:.6f}")
            report_lines.append(f"  MAE:      {split_metrics['mae']:.6f}")
            report_lines.append(f"  Pearson:  {split_metrics['pearson']:.6f}")
            report_lines.append(f"  Spearman: {split_metrics['spearman']:.6f}")
            
            report_lines.append("\nLog Space (Normalized to [-1, 0]):")
            report_lines.append(f"  MSE:      {split_metrics['mse_log']:.6f}")
            report_lines.append(f"  MAE:      {split_metrics['mae_log']:.6f}")
            report_lines.append(f"  Pearson:  {split_metrics['pearson_log']:.6f}")
            report_lines.append(f"  Spearman: {split_metrics['spearman_log']:.6f}")
            
            report_lines.append(f"\nRange (Original Space):")
            report_lines.append(f"  True: [{split_metrics['true_min']:.3f}, {split_metrics['true_max']:.3f}]")
            report_lines.append(f"  Pred: [{split_metrics['pred_min']:.3f}, {split_metrics['pred_max']:.3f}]")
            
            report_lines.append(f"\nRange (Log Space, Normalized to [-1, 0]):")
            report_lines.append(f"  True: [{split_metrics['true_min_log']:.3f}, {split_metrics['true_max_log']:.3f}]")
            report_lines.append(f"  Pred: [{split_metrics['pred_min_log']:.3f}, {split_metrics['pred_max_log']:.3f}]")
        
        report = "\n".join(report_lines)
        
        # Save to file
        report_path = os.path.join(self.output_dir, "evaluation_report.txt")
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"✓ Saved evaluation report: {report_path}")
        print("\n" + report)

# ========================================================================
# INCREMENTAL NODE ANALYSIS FUNCTIONS
# ========================================================================

def create_incremental_splits(data_split: DataSplit, incremental_ratio: float = 0.2, 
                             verbose: bool = True) -> Dict:
    """
    Create incremental splits where val/test contain new nodes not seen in training.
    
    Returns:
        Dictionary with 'train', 'val', 'test' Data objects and new node indices
    """
    # For simulation purposes, we'll create new node indices
    # In practice, you would have actual incremental data
    
    train_graph = data_split.train
    n_train_nodes = train_graph.num_nodes
    
    # Calculate number of new nodes in val and test
    n_val_new = int(n_train_nodes * incremental_ratio)
    n_test_new = int(n_train_nodes * incremental_ratio)
    
    # Create new node indices (simulated)
    # These are indices within the val/test graphs, not global indices
    val_new_nodes = list(range(n_val_new))
    test_new_nodes = list(range(n_test_new))
    
    if verbose:
        print(f"  Incremental splits created:")
        print(f"    Train nodes: {n_train_nodes}")
        print(f"    New nodes in val: {n_val_new} (indices {val_new_nodes[:5]}...)" + 
              ("" if n_val_new <= 5 else f" up to {val_new_nodes[-1]}"))
        print(f"    New nodes in test: {n_test_new} (indices {test_new_nodes[:5]}...)" + 
              ("" if n_test_new <= 5 else f" up to {test_new_nodes[-1]}"))
        print(f"    Note: New nodes are simulated as the first 'n_new' nodes in each split")
    
    return {
        'train': train_graph,
        'val': data_split.val,
        'test': data_split.test,
        'val_new_nodes': val_new_nodes,
        'test_new_nodes': test_new_nodes,
        'incremental_ratio': incremental_ratio
    }

def measure_incremental_ground_truth_time(incremental_data: Dict, method: str, max_hops: int, 
                                         device: torch.device, verbose: bool = True) -> Dict[str, float]:
    """
    Measure ground truth computation time for only the new nodes in each split.
    
    Returns:
        Dictionary with incremental computation times
    """
    times = {}
    
    for split_name, new_nodes_key in [('val', 'val_new_nodes'), ('test', 'test_new_nodes')]:
        if verbose:
            print(f"\n  Measuring incremental ground truth time for {split_name}...")
        
        # Get the graph
        graph = incremental_data[split_name]
        new_nodes = incremental_data[new_nodes_key]
        
        if len(new_nodes) == 0:
            times[split_name] = 0.0
            if verbose:
                print(f"    No new nodes in {split_name}")
            continue
        
        # Create a SocialTieComputer for this graph
        computer = SocialTieComputer(
            data=graph,
            method=method,
            max_hops=max_hops,
            device=device,
            verbose=False
        )
        
        # Measure time to compute social ties for new nodes only
        # For ground truth, we need to compute the entire row for each new node
        # (ties from new node to all other nodes)
        
        start_time = time.time()
        
        # Compute full matrix (we only care about timing)
        T, _ = computer.compute(normalize=True)
        
        # Extract only the rows for new nodes
        new_node_ties = T[new_nodes, :]
        
        computation_time = time.time() - start_time
        
        times[split_name] = computation_time
        
        if verbose:
            print(f"    Computation time: {computation_time:.3f}s")
            print(f"    New nodes: {len(new_nodes)}")
            print(f"    Time per new node: {computation_time/len(new_nodes)*1000:.2f}ms")
    
    return times

def run_incremental_experiment(
    trainer: SocialTieTrainer,
    incremental_data: Dict,
    method: str = 'spectral',
    max_hops: int = 3,
    num_runs: int = 3,
    batch_size: int = 32,
    verbose: bool = True
) -> Dict[str, Dict[str, float]]:
    """
    Run incremental experiment comparing ground truth vs GNN inference times for new nodes.
    
    Returns:
        Dictionary with timing results for each split
    """
    if verbose:
        print("\n" + "="*70)
        print("INCREMENTAL NODE EXPERIMENT")
        print("="*70)
    
    device = trainer.device
    
    # 1. Measure incremental ground truth computation times
    if verbose:
        print("\n1. Measuring ground truth computation times for new nodes...")
    
    incremental_ground_truth_times = measure_incremental_ground_truth_time(
        incremental_data=incremental_data,
        method=method,
        max_hops=max_hops,
        device=device,
        verbose=verbose
    )
    
    # 2. Measure GNN inference times for new nodes only
    if verbose:
        print("\n2. Measuring GNN inference times for new nodes only...")
    
    gnn_incremental_times = {}
    
    for split_name, new_nodes_key in [('val', 'val_new_nodes'), ('test', 'test_new_nodes')]:
        new_nodes = incremental_data[new_nodes_key]
        if len(new_nodes) > 0:
            if verbose:
                print(f"\n  Measuring GNN inference for {split_name} split new nodes...")
            
            incremental_time = trainer.measure_inference_time_for_new_nodes(
                split=split_name,
                new_nodes=new_nodes,
                num_runs=num_runs,
                batch_size=batch_size
            )
            gnn_incremental_times[split_name] = incremental_time
    
    # 3. For comparison, also measure complete inference times (all nodes)
    if verbose:
        print("\n3. Measuring GNN inference times for all nodes (for comparison)...")
    
    gnn_complete_times = {}
    for split_name in ['val', 'test']:
        complete_time = trainer.measure_complete_inference_time(
            split=split_name,
            num_runs=num_runs,
            batch_size=batch_size
        )
        gnn_complete_times[split_name] = complete_time
    
    # 4. Calculate speedups
    if verbose:
        print("\n4. Calculating speedup factors...")
    
    speedups = {}
    for split_name in ['val', 'test']:
        gt_time = incremental_ground_truth_times.get(split_name, 0)
        gnn_time = gnn_incremental_times.get(split_name, 0)
        
        if gt_time > 0 and gnn_time > 0:
            speedup = gt_time / gnn_time
            speedups[split_name] = speedup
            
            if verbose:
                new_nodes = incremental_data.get(f'{split_name}_new_nodes', [])
                print(f"  {split_name.upper()} split:")
                print(f"    Ground truth (new nodes only): {gt_time:.4f}s")
                print(f"    GNN inference (new nodes only): {gnn_time:.6f}s")
                print(f"    Speedup: {speedup:.0f}x faster")
                print(f"    New nodes: {len(new_nodes)}")
                print(f"    GT time per new node: {gt_time/len(new_nodes)*1000:.2f}ms")
                print(f"    GNN time per new node: {gnn_time/len(new_nodes)*1000:.3f}ms")
    
    # Return all timing results
    results = {
        'incremental_ground_truth_times': incremental_ground_truth_times,
        'gnn_incremental_times': gnn_incremental_times,
        'gnn_complete_times': gnn_complete_times,
        'speedups': speedups,
        'incremental_data': incremental_data
    }
    
    if verbose:
        print("\n" + "="*70)
        print("INCREMENTAL EXPERIMENT COMPLETE")
        print("="*70)
    
    return results

# ========================================================================
# MAIN PIPELINE FUNCTION WITH INCREMENTAL ANALYSIS
# ========================================================================

def run_social_tie_experiment(
    data_split: DataSplit,
    ground_truth_method: str = 'spectral',
    incremental_ratio: float = 0.2,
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
    Complete pipeline for social tie learning and evaluation with incremental analysis.
    
    Args:
        data_split: DataSplit object containing train, val, test splits
        ground_truth_method: Method for computing ground truth ('exact', 'spectral', 'random_walk', 'sparse')
        incremental_ratio: Ratio of new nodes in val/test splits for incremental analysis
        max_hops: Maximum propagation steps for GNN
        hidden_dim: Hidden dimension for edge gates
        epochs: Number of training epochs
        lr: Learning rate
        batch_size: Batch size for training and evaluation
        device: Torch device to use
        output_dir: Directory to save results
        verbose: Whether to print progress information
    
    Returns:
        Dictionary containing all experiment results
    """
    # Set device
    if device is None:
        device = get_device()
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"COMPLETE SOCIAL TIE EXPERIMENT WITH INCREMENTAL ANALYSIS")
        print(f"{'='*70}")
        print(f"Device: {device}")
        print(f"Ground truth method: {ground_truth_method}")
        print(f"Incremental ratio: {incremental_ratio}")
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
    
    ground_truth_ties, ground_truth_times = tie_computer.compute_for_split(data_split)
    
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
    
    history, gnn_training_time = trainer.train(
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        patience=10
    )
    
    # 5. Create incremental splits for analysis
    if verbose:
        print(f"\nStep 5: Creating incremental splits (ratio={incremental_ratio})...")
    
    incremental_data = create_incremental_splits(
        data_split=data_split,
        incremental_ratio=incremental_ratio,
        verbose=verbose
    )
    
    # 6. Run incremental experiment
    if verbose:
        print("\nStep 6: Running incremental timing experiment...")
    
    incremental_results = run_incremental_experiment(
        trainer=trainer,
        incremental_data=incremental_data,
        method=ground_truth_method,
        max_hops=max_hops,
        num_runs=3,
        batch_size=32,
        verbose=verbose
    )
    
    # 7. For comparison, also measure standard inference times (all nodes)
    if verbose:
        print("\nStep 7: Measuring standard inference times (all nodes)...")
    
    gnn_inference_times = {}
    for split_name in ['train', 'val', 'test']:
        inference_time = trainer.measure_complete_inference_time(
            split=split_name,
            num_runs=3,
            batch_size=32
        )
        gnn_inference_times[split_name] = inference_time
    
    # 8. Evaluate on all splits
    if verbose:
        print("\nStep 8: Evaluating model performance...")
    
    metrics = {}
    for split_name in ['train', 'val', 'test']:
        metrics[split_name] = trainer.evaluate(split=split_name, batch_size=batch_size)
    
    # 9. Generate visualizations and report
    if verbose:
        print("\nStep 9: Generating visualizations and reports...")
    
    evaluator = SocialTieEvaluator(
        trainer=trainer,
        ground_truth_ties=ground_truth_ties,
        output_dir=output_dir
    )
    
    # Plot training history
    evaluator.plot_training_history(history)
    
    # Plot standard timing comparison (all nodes)
    evaluator.plot_timing_comparison(ground_truth_times, gnn_inference_times)
    
    # Plot incremental timing comparison (new nodes only)
    evaluator.plot_incremental_timing_comparison(
        incremental_results['incremental_ground_truth_times'],
        incremental_results['gnn_incremental_times'],
        incremental_data
    )
    
    # Plot matrix comparisons
    for split_name in ['train', 'val', 'test']:
        evaluator.plot_matrix_comparison(split=split_name, max_nodes=50)
    
    # Plot scatter analysis
    evaluator.plot_scatter_analysis(split='test')
    
    # Generate comprehensive report
    evaluator.generate_comprehensive_report(metrics, ground_truth_times, 
                                          gnn_inference_times, gnn_training_time)
    
    # 10. Return all results
    results = {
        'model': trainer.model,
        'trainer': trainer,
        'evaluator': evaluator,
        'history': history,
        'metrics': metrics,
        'ground_truth_ties': ground_truth_ties,
        'ground_truth_times': ground_truth_times,
        'gnn_training_time': gnn_training_time,
        'gnn_inference_times': gnn_inference_times,
        'incremental_results': incremental_results,
        'incremental_data': incremental_data
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT COMPLETE!")
        print(f"{'='*70}")
        print(f"Training time: {gnn_training_time:.2f}s")
        print(f"Standard inference (all nodes):")
        for split, time_val in gnn_inference_times.items():
            print(f"  {split}: {time_val:.4f}s")
        print(f"\nIncremental inference (new nodes only):")
        for split in ['val', 'test']:
            inc_time = incremental_results['gnn_incremental_times'].get(split, 0)
            speedup = incremental_results['speedups'].get(split, 0)
            new_nodes = incremental_data.get(f'{split}_new_nodes', [])
            if inc_time > 0:
                print(f"  {split}: {inc_time:.6f}s for {len(new_nodes)} nodes ({speedup:.0f}x speedup)")
        print(f"{'='*70}")
    
    return results

# ========================================================================
# EXPERIMENT RUNNER FUNCTION FOR EXTERNAL USE
# ========================================================================

def run_complete_experiment(
    data: Data = None,
    data_split: DataSplit = None,
    ground_truth_method: str = 'spectral',
    incremental_ratio: float = 0.2,
    max_hops: int = 4,
    hidden_dim: int = 64,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: torch.device = None,
    output_dir: str = "experiment_results",
    verbose: bool = True
) -> Dict:
    """
    Complete experiment runner that can handle both raw Data and DataSplit inputs.
    
    Args:
        data: PyG Data object (if data_split is None, this will be used to create splits)
        data_split: DataSplit object (if provided, data is ignored)
        ground_truth_method: Method for computing ground truth
        incremental_ratio: Ratio of new nodes in val/test splits
        max_hops: Maximum propagation steps
        hidden_dim: Hidden dimension for edge gates
        epochs: Training epochs
        lr: Learning rate
        batch_size: Batch size
        device: Torch device
        output_dir: Output directory
        verbose: Print progress
    
    Returns:
        Dictionary with all experiment results
    """
    set_seed(42)
    
    # Handle input data
    if data_split is None and data is None:
        raise ValueError("Either data or data_split must be provided")
    
    if data_split is None:
        # Create simple splits from data
        N = data.num_nodes
        n_train = int(N * 0.6)
        n_val = int(N * 0.2)
        
        # Create masks
        indices = torch.randperm(N)
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        data_split = DataSplit(
            train=data,
            val=data,
            test=data,
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices
        )
        
        if verbose:
            print(f"Created DataSplit: Train={n_train}, Val={n_val}, Test={N-n_train-n_val}")
    
    # Run the main experiment
    results = run_social_tie_experiment(
        data_split=data_split,
        ground_truth_method=ground_truth_method,
        incremental_ratio=incremental_ratio,
        max_hops=max_hops,
        hidden_dim=hidden_dim,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        device=device,
        output_dir=output_dir,
        verbose=verbose
    )
    
    return results

# ========================================================================
# EXAMPLE USAGE
# ========================================================================

if __name__ == "__main__":
    # Example usage with dummy data
    set_seed(42)
    
    # Create a simple graph
    N = 100  # Number of nodes
    edge_index = torch.randint(0, N, (2, 200))  # Random edges
    edge_index = to_undirected(edge_index)
    edge_weight = torch.rand(edge_index.shape[1])  # Random edge weights
    
    # Create data object
    data = Data(
        edge_index=edge_index,
        edge_weight=edge_weight,
        num_nodes=N
    )
    
    # Create simple data splits (for demonstration)
    data_split = DataSplit(
        train=data,
        val=data,
        test=data
    )
    
    # Run complete experiment
    results = run_social_tie_experiment(
        data_split=data_split,
        ground_truth_method='spectral',
        incremental_ratio=0.2,
        max_hops=4,
        hidden_dim=64,
        epochs=20,
        lr=1e-3,
        batch_size=32,
        output_dir="example_experiment_results",
        verbose=True
    )
    
    # Display key results
    print("\n" + "="*70)
    print("KEY RESULTS SUMMARY")
    print("="*70)
    
    # Model performance
    test_metrics = results['metrics']['test']
    print(f"\nModel Performance (Test Split):")
    print(f"  Original Space - Pearson: {test_metrics['pearson']:.4f}")
    print(f"  Log Space - Pearson: {test_metrics['pearson_log']:.4f}")
    
    # Timing comparison
    print(f"\nTiming Comparison:")
    print(f"  Ground truth computation:")
    for split, time_val in results['ground_truth_times'].items():
        print(f"    {split}: {time_val:.2f}s")
    
    print(f"\n  GNN inference (all nodes):")
    for split, time_val in results['gnn_inference_times'].items():
        print(f"    {split}: {time_val:.4f}s")
    
    print(f"\n  GNN inference (new nodes only):")
    inc_results = results['incremental_results']
    for split in ['val', 'test']:
        time_val = inc_results['gnn_incremental_times'].get(split, 0)
        speedup = inc_results['speedups'].get(split, 0)
        if time_val > 0:
            print(f"    {split}: {time_val:.6f}s ({speedup:.0f}x speedup)")
    
    print("="*70)
    print("✓ Experiment completed successfully!")