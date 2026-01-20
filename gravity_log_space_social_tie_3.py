#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 18:23:54 2026

@author: tajeet01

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
        
        # Apply output normalization instead of clamping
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
        
        return h_normalized

# ========================================================================
# SOCIAL TIE TRAINER - UPDATED WITH PROPER NORMALIZATION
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
    
    def measure_inference_time(self, split: str = 'test', num_runs: int = 5, batch_size: int = 32) -> float:
        """
        Measure average inference time for a batch of node pairs.
        
        Args:
            split: 'train', 'val', or 'test'
            num_runs: Number of runs to average over
            batch_size: Number of source-destination pairs to predict
        
        Returns:
            Average inference time in seconds PER BATCH
        """
        self.model.eval()
        
        if split == 'train':
            data = self.data_split.train
            src_nodes, dst_nodes, _, _ = self.train_pairs
        elif split == 'val':
            data = self.data_split.val
            src_nodes, dst_nodes, _, _ = self.val_pairs
        elif split == 'test':
            data = self.data_split.test
            src_nodes, dst_nodes, _, _ = self.test_pairs
        else:
            raise ValueError(f"Unknown split: {split}")
        
        # Ensure we have at least batch_size pairs
        n_available = len(src_nodes)
        if n_available < batch_size:
            # Use all available pairs
            actual_batch_size = n_available
            # Repeat pairs if needed for timing
            repeat_factor = math.ceil(batch_size / n_available)
            src_nodes = src_nodes.repeat(repeat_factor)
            dst_nodes = dst_nodes.repeat(repeat_factor)
            n_available = len(src_nodes)
        else:
            actual_batch_size = batch_size
        
        # Use a subset of pairs for timing measurement
        n_pairs = min(actual_batch_size * 10, n_available)
        indices = torch.randperm(n_available, device=self.device)[:n_pairs]
        src_batch = src_nodes[indices]
        dst_batch = dst_nodes[indices]
        
        # Warm-up run with safe indexing
        with torch.no_grad():
            warmup_size = min(actual_batch_size, len(src_batch))
            H = self.model(data, src_batch[:warmup_size])
            _ = H[torch.arange(warmup_size, device=self.device), dst_batch[:warmup_size]]
        
        # Measure inference time (FORWARD PASS ONLY for val/test)
        times = []
        for _ in range(num_runs):
            start_time = time.time()
            with torch.no_grad():
                # Process in batches
                for start in range(0, n_pairs, actual_batch_size):
                    end = min(start + actual_batch_size, n_pairs)
                    current_batch_size = end - start
                    
                    if current_batch_size == 0:
                        continue
                        
                    batch_src = src_batch[start:end]
                    batch_dst = dst_batch[start:end]
                    
                    H = self.model(data, batch_src)
                    predictions = H[torch.arange(current_batch_size, device=self.device), batch_dst]
                    _ = predictions.cpu()
            
            times.append(time.time() - start_time)
        
        avg_time = np.mean(times)
        
        # Calculate time per prediction
        predictions_per_run = n_pairs
        time_per_prediction = avg_time / predictions_per_run
        
        if self.verbose:
            print(f"  {split} split: {avg_time:.4f}s total for {n_pairs} predictions "
                  f"({time_per_prediction*1000:.2f}ms per prediction)")
        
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
# SOCIAL TIE EVALUATOR - UPDATED WITH NORMALIZATION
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
                ha='left', va='top',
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
            axes[1, i].set_title(f'Log Space (normalized to [-1, 0]): {log_titles[i]}', fontweight='bold')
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
# MAIN PIPELINE FUNCTION - UPDATED WITH PROPER NORMALIZATION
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
    
    # 5. Measure GNN inference times for each split (FORWARD PASS ONLY)
    if verbose:
        print("\nStep 5: Measuring GNN inference times (forward pass only)...")
    
    gnn_inference_times = {}
    for split_name in ['train', 'val', 'test']:
        inference_time = trainer.measure_inference_time(split=split_name, num_runs=5, batch_size=32)
        gnn_inference_times[split_name] = inference_time
        if verbose:
            print(f"  {split_name} split inference time: {inference_time:.4f}s")
    
    # 6. Evaluate on all splits
    if verbose:
        print("\nStep 6: Evaluating model...")
    
    metrics = {}
    for split_name in ['train', 'val', 'test']:
        metrics[split_name] = trainer.evaluate(split=split_name, batch_size=batch_size)
    
    # 7. Generate visualizations and report
    if verbose:
        print("\nStep 7: Generating visualizations and report...")
    
    evaluator = SocialTieEvaluator(
        trainer=trainer,
        ground_truth_ties=ground_truth_ties,
        output_dir=output_dir
    )
    
    # Plot training history
    evaluator.plot_training_history(history)
    
    # Plot timing comparison
    evaluator.plot_timing_comparison(ground_truth_times, gnn_inference_times)
    
    # Plot matrix comparisons
    for split_name in ['train', 'val', 'test']:
        evaluator.plot_matrix_comparison(split=split_name, max_nodes=50)
    
    # Plot scatter analysis
    evaluator.plot_scatter_analysis(split='test')
    
    # Generate comprehensive report
    evaluator.generate_comprehensive_report(metrics, ground_truth_times, 
                                          gnn_inference_times, gnn_training_time)
    
    # 8. Return results
    results = {
        'model': trainer.model,
        'trainer': trainer,
        'evaluator': evaluator,
        'history': history,
        'metrics': metrics,
        'ground_truth_ties': ground_truth_ties,
        'ground_truth_times': ground_truth_times,
        'gnn_training_time': gnn_training_time,
        'gnn_inference_times': gnn_inference_times
    }
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT COMPLETE!")
        print(f"GNN Training time: {gnn_training_time:.2f}s")
        print(f"Total ground truth computation time: {sum(ground_truth_times.values()):.2f}s")
        print(f"Total GNN inference time: {sum(gnn_inference_times.values()):.3f}s")
        if sum(gnn_inference_times.values()) > 0:
            total_speedup = sum(ground_truth_times.values()) / sum(gnn_inference_times.values())
            print(f"Total inference speedup: {total_speedup:.0f}x")
        print(f"{'='*70}")
    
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
    
    # Run experiment
    results = run_social_tie_experiment(
        data_split=data_split,
        ground_truth_method='spectral',
        max_hops=4,
        hidden_dim=64,
        epochs=20,
        lr=1e-3,
        batch_size=32,
        output_dir="experiment_results",
        verbose=True
    )
    
    # Check output ranges
    print("\nChecking output ranges:")
    print(f"Ground truth range: [{results['ground_truth_ties']['train'].min().item():.3f}, {results['ground_truth_ties']['train'].max().item():.3f}]")
    
    # Get predictions
    trainer = results['trainer']
    predictions = trainer.predict_full_matrix(split='test')
    print(f"Predictions range: [{predictions.min().item():.3f}, {predictions.max().item():.3f}]")
    
    # Display timing results
    print("\nTiming Summary:")
    print(f"Ground truth computation times: {results['ground_truth_times']}")
    print(f"GNN inference times (forward pass only): {results['gnn_inference_times']}")
    print(f"GNN training time: {results['gnn_training_time']:.2f}s")