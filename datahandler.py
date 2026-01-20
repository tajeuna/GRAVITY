#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 16:27:44 2026

@author: tajeet01
"""

import torch as th
import torch_geometric as pyg
import networkx as nx
import igraph
import pandas as pd
from itertools import combinations
import seaborn as sns
from finch import FINCH
from torch_geometric.utils import erdos_renyi_graph, barabasi_albert_graph
from torch_geometric.datasets import TUDataset, StochasticBlockModelDataset
import random
import torch
import warnings
import platform
from sklearn.model_selection import train_test_split
import numpy as np
from collections import Counter
from typing import Tuple, List, Dict, Optional

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'


warnings.filterwarnings('ignore')

def get_optimal_device():
    if th.backends.mps.is_available():  # Apple Silicon GPU
        return th.device('mps')
    else:
        return th.device('cpu')

device = get_optimal_device()
print(f"Using device: {device}")
print(f"System: {platform.system()} {platform.machine()}")

# Optimize CPU performance
if device.type == 'cpu':
    th.set_num_threads(th.get_num_threads())
    print(f"CPU threads: {th.get_num_threads()}")
elif device.type == 'mps':
    print("Using Apple Metal Performance Shaders (MPS)")
    
    


class SamplingSuite:
    """Centralized sampling utilities with enhanced inductive sampling modes.

    This class provides two explicit entry points:
    (i) :meth:`inductive` for graph-level or edge-induced graph splits, and
    (ii) :meth:`transductive` for node-mask splits on a single graph.

    Enhanced inductive sampling now supports two modes:
    1. 'progressive' (default): Progressive graph expansion where:
       - Train: train subgraph only
       - Validation: train + validation combined graph
       - Test: full graph (train + val + test)
    2. 'disjoint': Transfer learning with completely separate graphs

    Rationale
    ---------
    * Inductive experiments operate on multiple graphs (or subgraphs) and must
      not rely on node masks.
    * Transductive experiments operate on a single graph and must not create
      multiple graphs; instead, they create boolean masks.
    """

    @staticmethod
    def inductive(
        data,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        *,
        mode: str = 'progressive',
        stratify_edges: bool = False,
        random_state: int = 42,
    ):
        """Inductive sampling with two modes: progressive graph expansion or disjoint transfer.

        Parameters
        ----------
        data : torch_geometric.data.Data | Dataset-like | list[Data]
            Either a single graph (PyG Data) or a dataset/collection of graphs.
        train_ratio, val_ratio, test_ratio : float
            Split ratios (must sum to 1).
        mode : str, default='progressive'
            Inductive sampling mode:
            - 'progressive': Progressive graph expansion (train -> train+val -> full graph)
            - 'disjoint': Disjoint graphs for transfer learning
        stratify_edges : bool
            When sampling from a single graph, attempt stratification by
            endpoint label pairs.
        random_state : int
            Random seed used by sklearn.

        Returns
        -------
        tuple or dict
            For 'progressive' mode: (train_graph, val_graph, test_graph) where:
                - train_graph: subgraph with only train nodes
                - val_graph: subgraph with train + val nodes
                - test_graph: full graph with all nodes
            For 'disjoint' mode: (train_graph, val_graph, test_graph) where each
                is a completely separate subgraph.
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1."
        assert mode in ['progressive', 'disjoint'], "mode must be 'progressive' or 'disjoint'"

        # Case 1: a dataset/collection of graphs (already split by construction).
        if isinstance(data, tuple) and len(data) == 3:
            # Caller already provides (train, val, test).
            return data

        if isinstance(data, (list, tuple)):
            # For graph collections, use disjoint mode (transfer learning)
            return SamplingSuite._split_graph_collection(list(data), train_ratio, val_ratio, test_ratio,
                                                          random_state=random_state)

        # PyG datasets typically implement __len__ and __getitem__.
        if hasattr(data, "__len__") and hasattr(data, "__getitem__") and not isinstance(data, pyg.data.Data):
            graphs = [data[i] for i in range(len(data))]
            return SamplingSuite._split_graph_collection(graphs, train_ratio, val_ratio, test_ratio,
                                                         random_state=random_state)

        # Case 2: a single graph -> node-induced subgraph split with two modes
        if isinstance(data, pyg.data.Data):
            if mode == 'progressive':
                return SamplingSuite._progressive_graph_expansion(
                    data,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    stratify_edges=stratify_edges,
                    random_state=random_state,
                )
            else:  # disjoint mode
                return SamplingSuite._disjoint_graph_split(
                    data,
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    test_ratio=test_ratio,
                    stratify_edges=stratify_edges,
                    random_state=random_state,
                )

        raise TypeError(
            "Unsupported type for inductive sampling. Expected a PyG Data, a Dataset-like object, or a list/tuple of Data."
        )

    @staticmethod
    def _progressive_graph_expansion(
        data: pyg.data.Data,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        *,
        stratify_edges: bool = False,
        random_state: int = 42,
    ) -> Tuple[pyg.data.Data, pyg.data.Data, pyg.data.Data]:
        """
        Progressive graph expansion inductive sampling.
        
        Phase 1 (Train): Only training nodes and edges between them
        Phase 2 (Validation): Train + Validation nodes and all edges between them
        Phase 3 (Test): Full graph with all nodes
        
        This simulates a growing graph where new nodes appear over time.
        """
        num_nodes = data.num_nodes
        idx_all = np.arange(num_nodes)
        
        # Split nodes into train/val/test
        if stratify_edges and hasattr(data, "y") and data.y is not None:
            # Note: Node stratification for progressive expansion
            y = data.y.detach().cpu().numpy()
            try:
                train_idx, rem_idx = train_test_split(
                    idx_all,
                    train_size=train_ratio,
                    stratify=y,
                    random_state=random_state,
                )
                rem_y = y[rem_idx]
                val_share = val_ratio / (val_ratio + test_ratio)
                val_idx, test_idx = train_test_split(
                    rem_idx,
                    train_size=val_share,
                    stratify=rem_y,
                    random_state=random_state,
                )
            except:
                # Fallback to random split
                train_idx, rem_idx = train_test_split(idx_all, train_size=train_ratio, random_state=random_state)
                val_share = val_ratio / (val_ratio + test_ratio)
                val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)
        else:
            # Random split
            train_idx, rem_idx = train_test_split(idx_all, train_size=train_ratio, random_state=random_state)
            val_share = val_ratio / (val_ratio + test_ratio)
            val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)
        
        # Convert to tensors
        train_idx = torch.tensor(train_idx, dtype=torch.long)
        val_idx = torch.tensor(val_idx, dtype=torch.long)
        test_idx = torch.tensor(test_idx, dtype=torch.long)
        
        # Create masks for each split
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        
        # Create node sets for each phase
        train_nodes = train_idx
        train_val_nodes = torch.cat([train_idx, val_idx])
        all_nodes = torch.cat([train_idx, val_idx, test_idx])
        
        # Helper function to create subgraph
        def create_progressive_subgraph(node_indices, phase_name):
            """Create subgraph containing only specified nodes and edges between them."""
            node_set = set(node_indices.tolist())
            edge_index = data.edge_index
            
            # Find edges where both endpoints are in the node set
            src, dst = edge_index
            edge_mask = torch.tensor(
                [src[i].item() in node_set and dst[i].item() in node_set 
                 for i in range(src.size(0))],
                dtype=torch.bool
            )
            
            filtered_edges = edge_index[:, edge_mask]
            
            # Remap node indices
            mapping = {orig: new for new, orig in enumerate(node_indices.tolist())}
            remapped_edges = torch.stack([
                torch.tensor([mapping[src.item()] for src in filtered_edges[0]]),
                torch.tensor([mapping[dst.item()] for dst in filtered_edges[1]])
            ])
            
            # Create subgraph data
            sub_data = pyg.data.Data()
            sub_data.x = data.x[node_indices] if data.x is not None else None
            sub_data.edge_index = remapped_edges
            sub_data.y = data.y[node_indices] if data.y is not None else None
            sub_data.num_nodes = len(node_indices)
            
            # Store original indices for reference
            sub_data.original_indices = node_indices
            
            # Create masks relative to this subgraph
            if phase_name == 'train':
                sub_data.train_mask = torch.ones(len(node_indices), dtype=torch.bool)
                sub_data.val_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.test_mask = torch.zeros(len(node_indices), dtype=torch.bool)
            elif phase_name == 'val':
                sub_data.train_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.train_mask[:len(train_idx)] = True
                sub_data.val_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.val_mask[len(train_idx):] = True
                sub_data.test_mask = torch.zeros(len(node_indices), dtype=torch.bool)
            else:  # test
                sub_data.train_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.train_mask[:len(train_idx)] = True
                sub_data.val_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.val_mask[len(train_idx):len(train_idx)+len(val_idx)] = True
                sub_data.test_mask = torch.zeros(len(node_indices), dtype=torch.bool)
                sub_data.test_mask[len(train_idx)+len(val_idx):] = True
            
            return sub_data
        
        # Create graphs for each phase
        train_graph = create_progressive_subgraph(train_nodes, 'train')
        val_graph = create_progressive_subgraph(train_val_nodes, 'val')
        test_graph = create_progressive_subgraph(all_nodes, 'test')
        
        print(f"Progressive expansion - Nodes: Train={len(train_nodes)}, Train+Val={len(train_val_nodes)}, All={len(all_nodes)}")
        print(f"Progressive expansion - Edges: Train={train_graph.edge_index.size(1)}, Val={val_graph.edge_index.size(1)}, Test={test_graph.edge_index.size(1)}")
        
        return train_graph, val_graph, test_graph

    @staticmethod
    def _disjoint_graph_split(
        data: pyg.data.Data,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        *,
        stratify_edges: bool = False,
        random_state: int = 42,
    ) -> Tuple[pyg.data.Data, pyg.data.Data, pyg.data.Data]:
        """
        Disjoint graph split for transfer learning.
        
        Creates three completely separate subgraphs with no overlapping nodes.
        Each subgraph contains only nodes from its split and edges between them.
        """
        num_nodes = data.num_nodes
        idx_all = np.arange(num_nodes)
        
        # Split nodes into train/val/test
        if stratify_edges and hasattr(data, "y") and data.y is not None:
            y = data.y.detach().cpu().numpy()
            try:
                train_idx, rem_idx = train_test_split(
                    idx_all,
                    train_size=train_ratio,
                    stratify=y,
                    random_state=random_state,
                )
                rem_y = y[rem_idx]
                val_share = val_ratio / (val_ratio + test_ratio)
                val_idx, test_idx = train_test_split(
                    rem_idx,
                    train_size=val_share,
                    stratify=rem_y,
                    random_state=random_state,
                )
            except:
                # Fallback to random split
                train_idx, rem_idx = train_test_split(idx_all, train_size=train_ratio, random_state=random_state)
                val_share = val_ratio / (val_ratio + test_ratio)
                val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)
        else:
            train_idx, rem_idx = train_test_split(idx_all, train_size=train_ratio, random_state=random_state)
            val_share = val_ratio / (val_ratio + test_ratio)
            val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)
        
        # Convert to tensors
        train_idx = torch.tensor(train_idx, dtype=torch.long)
        val_idx = torch.tensor(val_idx, dtype=torch.long)
        test_idx = torch.tensor(test_idx, dtype=torch.long)
        
        # Helper function to create disjoint subgraph
        def create_disjoint_subgraph(node_indices, split_name):
            """Create subgraph containing only specified nodes and edges between them."""
            node_set = set(node_indices.tolist())
            edge_index = data.edge_index
            
            # Find edges where both endpoints are in the node set
            src, dst = edge_index
            edge_mask = torch.tensor(
                [src[i].item() in node_set and dst[i].item() in node_set 
                 for i in range(src.size(0))],
                dtype=torch.bool
            )
            
            filtered_edges = edge_index[:, edge_mask]
            
            # Remap node indices
            mapping = {orig: new for new, orig in enumerate(node_indices.tolist())}
            remapped_edges = torch.stack([
                torch.tensor([mapping[src.item()] for src in filtered_edges[0]]),
                torch.tensor([mapping[dst.item()] for dst in filtered_edges[1]])
            ])
            
            # Create subgraph data
            sub_data = pyg.data.Data()
            sub_data.x = data.x[node_indices] if data.x is not None else None
            sub_data.edge_index = remapped_edges
            sub_data.y = data.y[node_indices] if data.y is not None else None
            sub_data.num_nodes = len(node_indices)
            
            # All nodes in disjoint subgraph belong to the same split
            sub_data.train_mask = torch.ones(len(node_indices), dtype=torch.bool) if split_name == 'train' else torch.zeros(len(node_indices), dtype=torch.bool)
            sub_data.val_mask = torch.ones(len(node_indices), dtype=torch.bool) if split_name == 'val' else torch.zeros(len(node_indices), dtype=torch.bool)
            sub_data.test_mask = torch.ones(len(node_indices), dtype=torch.bool) if split_name == 'test' else torch.zeros(len(node_indices), dtype=torch.bool)
            
            # Store original indices
            sub_data.original_indices = node_indices
            
            return sub_data
        
        # Create three disjoint subgraphs
        train_graph = create_disjoint_subgraph(train_idx, 'train')
        val_graph = create_disjoint_subgraph(val_idx, 'val')
        test_graph = create_disjoint_subgraph(test_idx, 'test')
        
        print(f"Disjoint transfer - Nodes: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")
        print(f"Disjoint transfer - Edges: Train={train_graph.edge_index.size(1)}, Val={val_graph.edge_index.size(1)}, Test={test_graph.edge_index.size(1)}")
        
        # Warning if there's any overlap in edges (shouldn't happen with disjoint nodes)
        train_nodes_set = set(train_idx.tolist())
        val_nodes_set = set(val_idx.tolist())
        test_nodes_set = set(test_idx.tolist())
        
        if len(train_nodes_set & val_nodes_set) > 0 or len(train_nodes_set & test_nodes_set) > 0 or len(val_nodes_set & test_nodes_set) > 0:
            warnings.warn("Node overlap detected in disjoint mode. This may not be true transfer learning.")
        
        return train_graph, val_graph, test_graph

    @staticmethod
    def transductive(
        data: pyg.data.Data,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        *,
        stratify_nodes: bool = True,
        random_state: int = 42,
    ):
        """Transductive sampling: create (or keep) node masks on a single graph."""
        assert isinstance(data, pyg.data.Data), "transductive_sampling expects a single PyG Data graph."
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1."

        # If masks already exist, assume caller wants to reuse them.
        if hasattr(data, "train_mask") and data.train_mask is not None:
            return data

        num_nodes = int(data.num_nodes)
        idx_all = np.arange(num_nodes)

        # Stratify by node labels when available and feasible.
        y = None
        if hasattr(data, "y") and data.y is not None and data.y.numel() == num_nodes:
            y = data.y.detach().cpu().numpy()
        
        try:
            if stratify_nodes and y is not None:
                # Need at least 2 samples per class for stratification.
                counts = Counter(y.tolist())
                if min(counts.values()) < 2:
                    raise ValueError("Insufficient samples per class for stratification")

                train_idx, rem_idx = train_test_split(
                    idx_all,
                    train_size=train_ratio,
                    stratify=y,
                    random_state=random_state,
                )
                rem_y = y[rem_idx]
                val_share = val_ratio / (val_ratio + test_ratio)
                # Validate remaining stratification.
                rem_counts = Counter(rem_y.tolist())
                if min(rem_counts.values()) < 2:
                    raise ValueError("Insufficient remaining samples per class for stratified val/test")
                val_idx, test_idx = train_test_split(
                    rem_idx,
                    train_size=val_share,
                    stratify=rem_y,
                    random_state=random_state,
                )
            else:
                raise ValueError("No stratification requested or labels unavailable")
        except ValueError as e:
            print(f"Transductive stratification failed: {e}. Falling back to random split.")
            train_idx, rem_idx = train_test_split(idx_all, train_size=train_ratio, random_state=random_state)
            val_share = val_ratio / (val_ratio + test_ratio)
            val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)

        # Build boolean masks.
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[torch.tensor(train_idx, dtype=torch.long)] = True
        val_mask[torch.tensor(val_idx, dtype=torch.long)] = True
        test_mask[torch.tensor(test_idx, dtype=torch.long)] = True

        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        return data

    @staticmethod
    def _split_graph_collection(graphs, train_ratio, val_ratio, test_ratio, *, random_state=42):
        """Split a collection of graphs into train/val/test sets (disjoint mode)."""
        n = len(graphs)
        if n < 3:
            raise ValueError("Need at least 3 graphs to create train/val/test splits.")
        idx = np.arange(n)
        train_idx, rem_idx = train_test_split(idx, train_size=train_ratio, random_state=random_state)
        val_share = val_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(rem_idx, train_size=val_share, random_state=random_state)
        train_graphs = [graphs[i] for i in train_idx]
        val_graphs = [graphs[i] for i in val_idx]
        test_graphs = [graphs[i] for i in test_idx]
        return train_graphs, val_graphs, test_graphs

class load_data:
    
    def __init__(self, path_to_data=None):
        self.path_to_data = path_to_data
        
    def pyg_social_net(self, name=None, tu_index=0):
        """
        Load various graph datasets including Planetoid, Amazon, Karate, TUDataset, and synthetic graphs
        
        Args:
            name (str): Dataset name
            tu_index (int): Index for TUDataset graphs (default: 0 for first graph)
        """
        gr = None
        data = None
        
        # Planetoid datasets (citation networks)
        if name == 'Cora':
            gr = pyg.datasets.Planetoid(root='/tmp/Cora', name='Cora')[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y, 
                               train_mask=gr.train_mask, val_mask=gr.val_mask, test_mask=gr.test_mask)
            
        elif name == 'Citeseer':
            gr = pyg.datasets.Planetoid(root='/tmp/Citeseer', name='Citeseer')[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y, 
                               train_mask=gr.train_mask, val_mask=gr.val_mask, test_mask=gr.test_mask)
            
        elif name == 'Pubmed':
            gr = pyg.datasets.Planetoid(root='/tmp/Pubmed', name='Pubmed')[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y, 
                               train_mask=gr.train_mask, val_mask=gr.val_mask, test_mask=gr.test_mask)
        
        # Amazon dataset
        elif name == 'Computers':
            gr = pyg.datasets.Amazon(root='/tmp/Amazon', name='Computers')[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            
        elif name == 'Photo':
            gr = pyg.datasets.Amazon(root='/tmp/Amazon', name='Photo')[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            
        # Karate Club
        elif name == 'Karate':
            gr = pyg.datasets.KarateClub()[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y, train_mask=gr.train_mask)
        
        # TU Dataset - Small molecular/chemical graphs
        elif name == 'MUTAG':
            dataset = TUDataset(root='/tmp/MUTAG', name='MUTAG')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"MUTAG graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'ENZYMES':
            dataset = TUDataset(root='/tmp/ENZYMES', name='ENZYMES')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"ENZYMES graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'PROTEINS':
            dataset = TUDataset(root='/tmp/PROTEINS', name='PROTEINS')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"PROTEINS graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'COLLAB':
            dataset = TUDataset(root='/tmp/COLLAB', name='COLLAB')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"COLLAB graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'IMDB-BINARY':
            dataset = TUDataset(root='/tmp/IMDB-BINARY', name='IMDB-BINARY')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"IMDB-BINARY graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'REDDIT-BINARY':
            dataset = TUDataset(root='/tmp/REDDIT-BINARY', name='REDDIT-BINARY')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"REDDIT-BINARY graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
            
        elif name == 'NCI1':
            dataset = TUDataset(root='/tmp/NCI1', name='NCI1')
            gr = dataset[tu_index]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            print(f"NCI1 graph {tu_index}: {gr.num_nodes} nodes, {gr.num_edges} edges")
        
        # Synthetic small graphs
        elif name == 'SBM':
            # Stochastic Block Model with 3 communities of 10 nodes each
            dataset = StochasticBlockModelDataset(
                root='/tmp/SBM', 
                block_sizes=[10, 10, 10], 
                edge_probs=[[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
            )
            gr = dataset[0]
            data = pyg.data.Data(x=gr.x, edge_index=gr.edge_index, y=gr.y)
            
        elif name == 'ErdosRenyi':
            # Erdős–Rényi random graph
            num_nodes = 50
            edge_index = erdos_renyi_graph(num_nodes=num_nodes, edge_prob=0.1)
            data = pyg.data.Data(
                x=torch.ones(num_nodes, 1),  # Dummy features
                edge_index=edge_index,
                num_nodes=num_nodes
            )
            
        elif name == 'BarabasiAlbert':
            # Barabási–Albert preferential attachment
            num_nodes = 50
            edge_index = barabasi_albert_graph(num_nodes=num_nodes, num_edges=2)
            data = pyg.data.Data(
                x=torch.ones(num_nodes, 1),  # Dummy features
                edge_index=edge_index,
                num_nodes=num_nodes
            )
            
        elif name == 'Cycle':
            # Simple cycle graph
            num_nodes = 20
            data = self._create_cycle_graph(num_nodes)
            
        elif name == 'Grid':
            # 2D grid graph
            data = self._create_grid_graph(5, 5)  # 5x5 grid
            
        else:
            raise ValueError(f"Unknown dataset name: {name}. Use get_available_datasets() for options.")
        
        # Ensure node features exist
        if data.x is None:
            data.x = torch.ones(data.num_nodes, 1)
        
        # Move to optimal device
        data = self._move_to_device(data)
        
        print(f"Dataset: {data}")
        return data

    
    def get_webkb_graph(self, name=None, clustering='Label propagation'):
        """Load WebKB citation network datasets with custom clustering"""
        relations = pd.read_table(self.path_to_data+'/'+name+'.cites', sep=' ', header=None)
        contents = pd.read_table(self.path_to_data+'/'+name+'.content', sep='\t', header=None)
        relations.columns = ['source', 'target']
        
        head_contents = []
        for i in range(len(list(contents))):
            if i == 0: 
                head_contents.append('nodes')
            elif i == len(list(contents))-1: 
                head_contents.append('label')
            else: 
                head_contents.append('c'+str(i))
        contents.columns = head_contents
        
        distinct_labels = list(set(contents.label))
        contents.label = [distinct_labels.index(el) for el in contents.label]
        nodes = contents.nodes.tolist()
        source = th.tensor([nodes.index(n) for n in relations.source])
        target = th.tensor([nodes.index(n) for n in relations.target])
        
        edge_index = th.stack([source, target], dim=0)
        data = pyg.data.Data(edge_index=edge_index)
        data.x = th.tensor(contents.loc[:, list(contents)[1:-1]].values, dtype=th.float)
        
        # Community detection using iGraph
        ig_g = igraph.Graph()
        ig_g.add_vertices(data.num_nodes)
        ig_g.add_edges([(u, v) for u, v in zip(data.edge_index[0].tolist(), data.edge_index[1].tolist())])
        
        classes = [0]*data.num_nodes
        cpt = 0
        if clustering == 'Markov':
            for cl in ig_g.community_walktrap().as_clustering():
                for n in cl:
                    classes[n] = cpt
                cpt += 1
        elif clustering == 'Label propagation':
            for cl in ig_g.community_label_propagation():
                for n in cl:
                    classes[n] = cpt
                cpt += 1
        elif clustering == 'Infomap':
            for cl in ig_g.community_infomap():
                for n in cl:
                    classes[n] = cpt
                cpt += 1
        elif clustering == 'Finch':
            split_data = FINCH(data.x.detach().cpu().numpy())[0][:,-1]
            classes = [split_data[i] for i in range(data.num_nodes)]
                
        data.y = th.tensor(classes)
        
        # Create NetworkX graph for visualization
        nx_g = nx.Graph()
        nx_g.add_nodes_from(data.edge_index[0].tolist())
        nx_g.add_edges_from([(u, v) for u, v in zip(data.edge_index[0].tolist(), data.edge_index[1].tolist())])
        
        for n in data.edge_index[0].tolist():
            nx_g.nodes[n]['features'] = data.x[n, :].numpy()
            nx_g.nodes[n]['label'] = data.y[n].item()
            
        print(th.unique(data.y).tolist())
            
        unique_colors = [sns.color_palette('Paired')[c] for c in th.unique(data.y).tolist()]
        
        for n in data.edge_index[0].tolist():
            nx_g.nodes[n]['color'] = unique_colors[classes[n]]
        
        return data, nx_g
    
    def gml_data_to_network(self, clustering='Label propagation'):
        """Load GML format network data with community detection"""
        nx_g = nx.read_gml(self.path_to_data)
        ig_g = igraph.Graph()
        source, destination = [], []
        nodes = list(nx_g.nodes())
        ig_g.add_vertices(len(nodes))
        
        for u, v in nx_g.edges():
            source.append(nodes.index(u))
            destination.append(nodes.index(v))
        ig_g.add_edges([(u, v) for u, v in zip(source, destination)])
        
        edge_index = th.tensor([source, destination], dtype=th.long)
        data = pyg.data.Data(edge_index=edge_index)
        
        A = th.zeros(data.num_nodes, data.num_nodes)
        data.edge_attr = th.ones(len(nx_g.edges()))
        
        for i, j in zip(data.edge_index[0], data.edge_index[1]):  
            A[i.item(), j.item()] = data.edge_attr[i]
        
        data.x = A
        classes = []
        cpt = 0
        
        if 'value' in nx_g.nodes[nodes[0]]:
            for n in nodes:
                nx_g.nodes[n]['label'] = nx_g.nodes[n]['value']
                if nx_g.nodes[n]['value'] not in classes:
                    classes.append(nx_g.nodes[n]['value'])
            print('--------------------------------------------')
            print(classes)
        else:
            if clustering == 'Markov':
                for cl in ig_g.community_walktrap().as_clustering():
                    for n in cl:
                        nx_g.nodes[nodes[n]]['label'] = cpt
                    classes.append(cpt)
                    cpt += 1
            elif clustering == 'Label propagation':
                for cl in ig_g.community_label_propagation():
                    for n in cl:
                        nx_g.nodes[nodes[n]]['label'] = cpt
                    classes.append(cpt)
                    cpt += 1
            elif clustering == 'Infomap':
                for cl in ig_g.community_infomap():
                    for n in cl:
                        nx_g.nodes[nodes[n]]['label'] = cpt
                    classes.append(cpt)
                    cpt += 1
                    
        data.y = th.tensor([nx_g.nodes[n]['label'] for n in nodes])
        
        return data
    
    def random_k_nearest_neighbor_implicit_graph(self, k=4, inter_edges=2):
        """Create implicit graph from CSV data using k-nearest neighbors"""
        fr = pd.read_csv(self.path_to_data, index_col=0)
        frame = None
        cpt = 0
        
        for l in fr.label.unique():
            tmp = fr[fr.label == l]
            tmp = tmp.sample(int(len(tmp)*self.quantity))
            if cpt == 0:
                frame = tmp
            else:
                frame = pd.concat([frame, tmp], axis=0)
            cpt += 1
            
        columns = [col for col in frame.columns if col != 'label']
        
        weighting = lambda x1, x2: th.exp(-1*th.cdist(x1.reshape(1,-1), x2.reshape(1,-1)) + .0001)[0]
        
        X = th.from_numpy(frame.loc[:, columns].values)
        source, target = [], []
        weights = []
        
        for e1, e2 in combinations(range(len(X)), 2):
            w = weighting(X[e1], X[e2])
            if w > 0.5:
                source.append(e1)
                target.append(e2)
                weights.append(w.item())
        
        edge_index = th.tensor([source, target], dtype=th.long)
        data = pyg.data.Data(edge_index=edge_index)
        data.x = X
        data.edge_attr = th.tensor(weights)
        
        return data

    # Helper methods for synthetic graphs
    def _create_cycle_graph(self, num_nodes):
        """Create a cycle graph"""
        edges = [[i, (i+1) % num_nodes] for i in range(num_nodes)]
        edge_index = torch.tensor(edges).t()
        # Make undirected
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        
        return pyg.data.Data(
            x=torch.ones(num_nodes, 1),
            edge_index=edge_index,
            num_nodes=num_nodes
        )
    
    def _create_grid_graph(self, height, width):
        """Create a 2D grid graph"""
        edges = []
        num_nodes = height * width
        
        for i in range(height):
            for j in range(width):
                node_id = i * width + j
                # Right neighbor
                if j < width - 1:
                    edges.append([node_id, node_id + 1])
                # Bottom neighbor
                if i < height - 1:
                    edges.append([node_id, node_id + width])
        
        edge_index = torch.tensor(edges).t()
        # Make undirected
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        
        return pyg.data.Data(
            x=torch.ones(num_nodes, 1),
            edge_index=edge_index,
            num_nodes=num_nodes
        )
    
    def _move_to_device(self, data):
        """Move data to optimal device with error handling"""
        if device.type == 'mps':
            try:
                data = data.to(device)
            except Exception as e:
                print(f"MPS not fully compatible ({e}), falling back to CPU")
                device_final = th.device('cpu')
                data = data.to(device_final)
        else:
            data = data.to(device)
        return data
    
    def get_available_datasets(self):
        """Return list of available dataset names"""
        return [
            # Citation networks
            'Cora', 'Citeseer', 'Pubmed',
            # Product networks
            'Amazon',
            # Social networks
            'Karate',
            # TU datasets (molecular/chemical)
            'MUTAG', 'ENZYMES', 'PROTEINS', 'NCI1',
            # Synthetic graphs
            'SBM', 'ErdosRenyi', 'BarabasiAlbert', 'Cycle', 'Grid'
        ]
    
    def get_tu_dataset_info(self, name):
        """Get information about TU dataset"""
        if name in ['MUTAG', 'ENZYMES', 'PROTEINS', 'NCI1']:
            dataset = TUDataset(root=f'/tmp/{name}', name=name)
            print(f"{name} dataset:")
            print(f"  Number of graphs: {len(dataset)}")
            print(f"  Number of features: {dataset.num_features}")
            print(f"  Number of classes: {dataset.num_classes}")
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"  Sample graph: {sample.num_nodes} nodes, {sample.num_edges} edges")
            return dataset
        else:
            print(f"{name} is not a supported TU dataset")
            return None





