#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 18 03:55:45 2026

@author: tajeet01


SmartSocialTieComputer: A simplified class for computing social ties
Automatically chooses method based on graph size:
- Small graphs: Exact computation (ground truth)
- Large graphs: GNN-based approximation (trained on a small inductive sample)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.data import Data
from torch_scatter import scatter_add
from typing import Optional, Tuple
import numpy as np
import time
from datahandler import SamplingSuite as ss
from dataclasses import dataclass


@dataclass
class DataSplit:
    """Container for train/val/test splits."""
    train: Data
    val: Data
    test: Data
    train_indices: Optional[torch.Tensor] = None
    val_indices: Optional[torch.Tensor] = None
    test_indices: Optional[torch.Tensor] = None


class EdgeGates(nn.Module):
    """Simple edge gating mechanism for GNN approximation."""
    
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),  # [factor_raw, attn_logit]
        )
    
    def forward(self, log_s_u, log_s_v, log_w_uv):
        x = torch.stack([log_s_u, log_s_v, log_w_uv], dim=-1)
        out = self.net(x)
        factor = torch.sigmoid(out[:, 0])  # (0, 1)
        attn_logit = out[:, 1]
        return factor, attn_logit


class FastSocialTieGNN(nn.Module):
    """
    Fast GNN for social tie approximation.
    For large graphs, trained on a small inductive sample.
    """
    
    def __init__(self, steps: int = 3, hidden_edge: int = 64):
        super().__init__()
        self.steps = steps
        self.gates = EdgeGates(hidden=hidden_edge)
    
    def forward(self, data: Data, src_nodes: torch.Tensor) -> torch.Tensor:
        device = data.edge_index.device
        N = data.num_nodes
        
        edge_index = data.edge_index
        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            edge_weight = data.edge_weight
        else:
            edge_weight = torch.ones(edge_index.shape[1], device=device)
        
        src_e = edge_index[0]
        dst_e = edge_index[1]
        
        # Compute node strengths
        s = scatter_add(edge_weight, src_e, dim=0, dim_size=N)
        
        eps = 1e-12
        log_s = torch.log(s.clamp_min(eps))
        log_w = torch.log(edge_weight.clamp_min(eps))
        
        # Learn edge factors and attention
        f_uv, attn_logit = self.gates(log_s[src_e], log_s[dst_e], log_w)
        
        # FIXED: Add dimension argument to softmax
        # We want to softmax over source nodes for each destination node
        alpha = F.softmax(attn_logit, dim=0)  # Fixed: added dim argument
        
        # Initialize: one-hot at source
        B = src_nodes.numel()
        h = torch.zeros((B, N), device=device, dtype=torch.float)
        h[torch.arange(B, device=device), src_nodes] = 1.0
        
        # Multi-step propagation
        for _ in range(self.steps):
            cand = h[:, src_e] * f_uv.unsqueeze(0)
            weighted = cand * alpha.unsqueeze(0)
            
            h_next = torch.zeros((B, N), device=device, dtype=torch.float)
            for b in range(B):
                h_next[b] = scatter_add(weighted[b], dst_e, dim=0, dim_size=N)
            
            h = h_next.clamp(0, 1)  # Keep in [0, 1]
        
        # Ensure self-ties are 1.0
        for b in range(B):
            h[b, src_nodes[b]] = 1.0
        
        return h


class SmartSocialTieComputer:
    """
    Smart social tie computer that automatically chooses method based on graph size.
    
    Args:
        graph_size_threshold: Threshold for choosing method (default: 500 nodes)
        gnn_train_ratio: Ratio of nodes to use for GNN training (default: 0.3)
        max_hops: Maximum hops for exact computation (default: 3)
        device: PyTorch device (default: 'cpu')
        verbose: Whether to print progress information
    """
    
    def __init__(self, 
                 graph_size_threshold: int = 500,
                 gnn_train_ratio: float = 0.3,
                 max_hops: int = 3,
                 device: torch.device = None,
                 verbose: bool = True):
        
        self.threshold = graph_size_threshold
        self.gnn_train_ratio = gnn_train_ratio
        self.max_hops = max_hops
        self.verbose = verbose
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Store trained GNN model (if needed for large graphs)
        self.gnn_model = None
        self.gnn_trained = False
        
        if verbose:
            print(f"SmartSocialTieComputer initialized:")
            print(f"  Size threshold: {self.threshold} nodes")
            print(f"  GNN train ratio: {self.gnn_train_ratio}")
            print(f"  Max hops: {self.max_hops}")
            print(f"  Device: {self.device}")
    
    def compute_exact_social_ties(self, data: Data) -> torch.Tensor:
        """
        Compute exact social ties using shortest paths (for small graphs).
        
        Args:
            data: PyG Data object with edge_index and optional edge_weight
        
        Returns:
            T: Social tie matrix in [0, 1] range
        """
        if self.verbose:
            print(f"  Computing EXACT social ties for {data.num_nodes} nodes...")
            start_time = time.time()
        
        N = data.num_nodes
        
        # Convert to NetworkX for path computation
        G = nx.Graph()
        G.add_nodes_from(range(N))
        
        # Add edges with weights - convert to Python float for NetworkX
        if hasattr(data, 'edge_weight') and data.edge_weight is not None:
            edge_weight_np = data.edge_weight.cpu().numpy()
        else:
            edge_weight_np = np.ones(data.edge_index.shape[1])
        
        for i in range(data.edge_index.shape[1]):
            src = data.edge_index[0, i].item()
            dst = data.edge_index[1, i].item()
            weight = float(edge_weight_np[i])  # Convert to Python float
            G.add_edge(src, dst, weight=weight)
        
        # Initialize tie matrix on device
        T = torch.zeros(N, N, device=self.device)
        
        # Compute degrees directly from edge_weight without creating adj matrix
        degrees = torch.zeros(N, device=self.device)
        for i in range(data.edge_index.shape[1]):
            src = data.edge_index[0, i].item()
            dst = data.edge_index[1, i].item()
            if hasattr(data, 'edge_weight') and data.edge_weight is not None:
                weight = data.edge_weight[i].item()
            else:
                weight = 1.0
            degrees[src] += weight
            degrees[dst] += weight
        
        degrees_np = degrees.cpu().numpy()
        
        # Compute exact ties
        for i in range(N):
            # Use BFS for shortest paths up to max_hops
            try:
                # Get shortest paths to all nodes within max_hops
                paths = nx.single_source_shortest_path(G, i, cutoff=self.max_hops)
                
                for j, path in paths.items():
                    if i == j:
                        T[i, j] = 1.0
                        continue
                    
                    # Compute product along path
                    tie_product = 1.0
                    for k in range(len(path) - 1):
                        u, v = path[k], path[k+1]
                        
                        # Get degrees
                        deg_u = degrees_np[u]
                        deg_v = degrees_np[v]
                        
                        # Avoid division by zero
                        if deg_u == 0 or deg_v == 0:
                            tie_product = 0.0
                            break
                        
                        # Ratio from Eq. (3)
                        denominator = max(deg_u, deg_v)
                        tie_product *= deg_u / denominator
                    
                    T[i, j] = float(tie_product)  # Convert to Python float first
            
            except nx.NetworkXNoPath:
                # No path found, ties remain 0
                continue
        
        # Normalize to [0, 1] range
        T_min = T.min()
        T_max = T.max()
        if T_max - T_min > 1e-8:
            T = (T - T_min) / (T_max - T_min)
        
        # Ensure diagonal is 1.0
        T.fill_diagonal_(1.0)
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"    ✓ Computed exact ties in {elapsed:.2f}s")
            print(f"    Range: [{T.min().item():.3f}, {T.max().item():.3f}]")
        
        return T
    
    def create_inductive_sample(self, data: Data, sample_ratio: float = 0.3) -> DataSplit:
        """
        Create an inductive sample from the graph for GNN training.
        
        Args:
            data: Original graph data
            sample_ratio: Ratio of nodes to sample
        
        Returns:
            data_split: DataSplit object with train, val, test splits
        """
        
        if self.verbose:
            print("\nSplitting data...")
        
        train, val, test = ss.inductive(
            data=data,
            train_ratio=sample_ratio,
            val_ratio=(1-sample_ratio)/2,
            test_ratio=(1-sample_ratio)/2,
            mode='progressive'
        )
        
        # Create DataSplit object
        data_split = DataSplit(train=train, val=val, test=test)
        
        if self.verbose:
            print(f"  Created inductive sample:")
            print(f"    Train: {train.num_nodes} nodes, {train.edge_index.shape[1]} edges")
            print(f"    Val: {val.num_nodes} nodes, {val.edge_index.shape[1]} edges")
            print(f"    Test: {test.num_nodes} nodes, {test.edge_index.shape[1]} edges")
        
        return data_split
    
    def train_gnn_on_sample(self, sample_data: Data, epochs: int = 50, lr: float = 0.001) -> FastSocialTieGNN:
        """
        Train GNN on the inductive sample.
        
        Args:
            sample_data: PyG Data object for training
            epochs: Number of training epochs
            lr: Learning rate
        
        Returns:
            trained_model: Trained FastSocialTieGNN
        """
        if self.verbose:
            print(f"  Training GNN on sample of {sample_data.num_nodes} nodes...")
            start_time = time.time()
        
        # Compute ground truth on sample
        T_sample = self.compute_exact_social_ties(sample_data)
        
        # Initialize model
        model = FastSocialTieGNN(steps=self.max_hops, hidden_edge=64).to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        
        N_sample = sample_data.num_nodes
        
        # Train model
        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            
            # Predict for all source nodes
            src_nodes = torch.arange(N_sample, device=self.device)
            T_pred = model(sample_data, src_nodes)
            
            # Compute loss (MSE)
            loss = F.mse_loss(T_pred, T_sample)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            if self.verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                with torch.no_grad():
                    pearson = torch.corrcoef(
                        torch.stack([T_pred.flatten(), T_sample.flatten()])
                    )[0, 1].item()
                print(f"    Epoch {epoch:3d}: Loss = {loss.item():.4f}, Pearson = {pearson:.4f}")
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"    ✓ GNN trained in {elapsed:.2f}s")
        
        return model
    
    def compute_gnn_social_ties(self, data: Data) -> torch.Tensor:
        """
        Compute social ties using trained GNN (for large graphs).
        
        Args:
            data: PyG Data object
        
        Returns:
            T: Social tie matrix in [0, 1] range
        """
        if self.verbose:
            print(f"  Computing GNN social ties for {data.num_nodes} nodes...")
            start_time = time.time()
        
        N = data.num_nodes
        
        # Train GNN on inductive sample if not already trained
        if self.gnn_model is None or not self.gnn_trained:
            data_split = self.create_inductive_sample(data, self.gnn_train_ratio)
            self.gnn_model = self.train_gnn_on_sample(data_split.train)
            self.gnn_trained = True
            self.data_split = data_split  # Store for later use
        
        # Use trained GNN to compute ties for all nodes on the TEST split
        self.gnn_model.eval()
        with torch.no_grad():
            src_nodes = torch.arange(N, device=self.device)
            T = self.gnn_model(data, src_nodes)
        
        # Normalize to [0, 1] range
        T_min = T.min()
        T_max = T.max()
        if T_max - T_min > 1e-8:
            T = (T - T_min) / (T_max - T_min)
        
        # Ensure diagonal is 1.0
        T.fill_diagonal_(1.0)
        
        if self.verbose:
            elapsed = time.time() - start_time
            print(f"    ✓ Computed GNN ties in {elapsed:.2f}s")
            print(f"    Range: [{T.min().item():.3f}, {T.max().item():.3f}]")
        
        return T
    
    def compute_social_ties(self, data: Data) -> torch.Tensor:
        """
        Main method: Compute social ties using appropriate method.
        
        Args:
            data: PyG Data object with edge_index and optional edge_weight
        
        Returns:
            T: Social tie matrix in [0, 1] range
        """
        if not hasattr(data, 'edge_index'):
            raise ValueError("Input data must have edge_index attribute")
        
        # Ensure data is on correct device
        data = data.to(self.device)
        
        N = data.num_nodes
        
        if self.verbose:
            print(f"\nComputing social ties for graph with {N} nodes...")
        
        # Choose method based on graph size
        if N <= self.threshold:
            # Small graph: use exact computation
            T = self.compute_exact_social_ties(data)
        else:
            # Large graph: use GNN approximation
            T = self.compute_gnn_social_ties(data)
        
        # Post-processing: ensure proper range
        T = torch.clamp(T, 0.0, 1.0)
        
        if self.verbose:
            print(f"✓ Social tie computation complete!")
            print(f"  Matrix shape: {T.shape}")
            print(f"  Value range: [{T.min().item():.3f}, {T.max().item():.3f}]")
            print(f"  Mean tie strength: {T.mean().item():.3f}")
        
        return T
    
    def compute_pairwise_social_ties(self, data: Data, node_pairs: torch.Tensor) -> torch.Tensor:
        """
        Compute social ties only for specific node pairs (more efficient).
        
        Args:
            data: PyG Data object
            node_pairs: Tensor of shape [M, 2] containing (source, target) pairs
        
        Returns:
            ties: Tensor of shape [M] containing social ties for each pair
        """
        if self.verbose:
            print(f"\nComputing social ties for {len(node_pairs)} node pairs...")
        
        N = data.num_nodes
        M = node_pairs.shape[0]
        
        # Ensure node_pairs is on correct device and has correct dtype
        node_pairs = node_pairs.to(self.device)
        
        # Choose method based on graph size
        if N <= self.threshold:
            # Small graph: compute full matrix and extract pairs
            T_full = self.compute_exact_social_ties(data)
            ties = torch.zeros(M, device=self.device)
            for idx in range(M):
                i, j = node_pairs[idx, 0].item(), node_pairs[idx, 1].item()
                ties[idx] = T_full[i, j]
        else:
            # Large graph: use GNN but only for needed sources
            if self.gnn_model is None or not self.gnn_trained:
                data_split = self.create_inductive_sample(data, self.gnn_train_ratio)
                self.gnn_model = self.train_gnn_on_sample(data_split.train)
                self.gnn_trained = True
            
            self.gnn_model.eval()
            with torch.no_grad():
                # Get unique source nodes
                src_nodes = torch.unique(node_pairs[:, 0])
                
                # Compute predictions for these sources
                H = self.gnn_model(data, src_nodes)
                
                # Map back to original pairs
                ties = torch.zeros(M, device=self.device)
                src_to_idx = {src.item(): idx for idx, src in enumerate(src_nodes)}
                
                for idx in range(M):
                    i, j = node_pairs[idx, 0].item(), node_pairs[idx, 1].item()
                    if i in src_to_idx:
                        ties[idx] = H[src_to_idx[i], j]
        
        return ties


# ========================================================================
# SIMPLIFIED WRAPPER FUNCTION
# ========================================================================

def compute_social_ties_smart(
    edge_index: torch.Tensor,
    edge_weight: Optional[torch.Tensor] = None,
    num_nodes: Optional[int] = None,
    threshold: int = 5000,
    device: torch.device = None,
    verbose: bool = True
) -> torch.Tensor:
    """
    Simplified wrapper function for computing social ties.
    
    Args:
        edge_index: Edge indices of shape [2, E]
        edge_weight: Optional edge weights of shape [E]
        num_nodes: Number of nodes (if None, inferred from edge_index)
        threshold: Graph size threshold for method selection
        device: PyTorch device
        verbose: Whether to print progress
    
    Returns:
        Social tie matrix of shape [N, N]
    """
    if num_nodes is None:
        num_nodes = edge_index.max().item() + 1
    
    # Create Data object
    data = Data(
        edge_index=edge_index,
        edge_weight=edge_weight,
        num_nodes=num_nodes
    )
    
    # Create computer and compute ties
    computer = SmartSocialTieComputer(
        graph_size_threshold=threshold,
        device=device,
        verbose=verbose
    )
    
    return computer.compute_social_ties(data)


# ========================================================================
# EXAMPLE USAGE - FIXED
# ========================================================================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Example 1: Small graph (exact computation)
    print("="*60)
    print("EXAMPLE 1: Small Graph (Exact Computation)")
    print("="*60)
    
    N_small = 50
    E_small = 200
    
    # Create random small graph
    edge_index_small = torch.randint(0, N_small, (2, E_small))
    edge_weight_small = torch.rand(E_small)
    
    # Compute social ties
    T_small = compute_social_ties_smart(
        edge_index=edge_index_small,
        edge_weight=edge_weight_small,
        num_nodes=N_small,
        threshold=100,  # Small threshold to force exact computation
        verbose=True
    )
    
    # Visualize
    plt.figure(figsize=(10, 4))
    plt.subplot(121)
    plt.imshow(T_small.cpu().numpy(), cmap='viridis')
    plt.colorbar()
    plt.title(f"Small Graph Social Ties ({N_small} nodes)")
    plt.xlabel("Target node")
    plt.ylabel("Source node")
    
    # Example 2: Large graph (GNN approximation)
    print("\n" + "="*60)
    print("EXAMPLE 2: Large Graph (GNN Approximation)")
    print("="*60)
    
    N_large = 1000
    E_large = 5000
    
    # Create random large graph
    edge_index_large = torch.randint(0, N_large, (2, E_large))
    edge_weight_large = torch.rand(E_large)
    
    # Compute social ties
    T_large = compute_social_ties_smart(
        edge_index=edge_index_large,
        edge_weight=edge_weight_large,
        num_nodes=N_large,
        threshold=100,  # Small threshold to force GNN for larger graphs
        verbose=True
    )
    
    # Visualize a subset
    plt.subplot(122)
    subset_size = 100
    plt.imshow(T_large[:subset_size, :subset_size].cpu().numpy(), cmap='viridis')
    plt.colorbar()
    plt.title(f"Large Graph Social Ties (first {subset_size} nodes)")
    plt.xlabel("Target node")
    plt.ylabel("Source node")
    
    plt.tight_layout()
    plt.savefig("social_tie_examples.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✓ Examples completed successfully!")