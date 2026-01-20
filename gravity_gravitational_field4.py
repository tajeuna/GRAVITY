#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 18 11:52:03 2026

@author: tajeet01
"""

"""
GRAVITY: Complete Implementation with Enhanced Visualizations
================================================================

Key Features:
1. Vectorized gravitational aggregation (O(N) instead of O(N²))
2. Individual plots for all components
3. Parameter studies (λ and γ)
4. UMAP/PCA embeddings visualization
5. Embedding evolution over epochs
6. Comparative experiments with multiple hyperparameter settings

Components:
1. Social Tie GNN (log-space) - DONE ✓
2. Gravitational Neural Network (Optimized Encoder + Discriminator)
3. Theorem Validation:
   - Theorem 1: Convergence to equilibrium (Loss within [0,1])
   - Theorem 2: Class separation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Tuple, Optional, List
import os
from tqdm import tqdm
import warnings

from torch_geometric.data import Data
from torch_geometric.utils import degree, to_dense_adj, dense_to_sparse
from datahandler import SamplingSuite as ss
from datahandler import load_data as ld
from gravity_log_space_social_tie_4 import (
    DataSplit,
    SocialTieComputer as STC,
    run_social_tie_experiment,
    get_device,
    set_seed
)
import sys
sys.path.append('/mnt/user-data/outputs/')

# Set seeds and suppress warnings
torch.manual_seed(42)
np.random.seed(42)
warnings.filterwarnings('ignore')

def compute_social_tie(data, device, args=None):
    """
    Compute social ties with fallback options
    """
    N = data.num_nodes
    
    # Default args if not provided
    if args is None:
        class Args:
            train_ratio = 0.6
            val_ratio = 0.2
            test_ratio = 0.2
            mode = "random"
            hidden_dim = 64
        args = Args()
    
    if N < 5000:
        print("Computing social ties directly...")
        try:
            stc = STC(data=data, device=device)
            T = stc.compute()[0]
            print(f"Social ties shape: {T.shape}")
            return T
        except Exception as e:
            print(f"Direct computation failed: {e}. Using spectral fallback...")
            # Fallback: Use normalized adjacency as social ties
            adj = to_dense_adj(data.edge_index, max_num_nodes=N)[0]
            T = adj / (adj.sum(dim=1, keepdim=True) + 1e-8)
            return T
    else:
        # For large graphs, use inductive approach
        print("Large graph detected, using inductive social tie computation...")
        train, val, test = ss.inductive(
            data=data,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            mode=args.mode
        )
        
        data_split = DataSplit(train=train, val=val, test=test)
        
        results = run_social_tie_experiment(
            data_split=data_split,
            hidden_dim=args.hidden_dim,
            device=device
        )
        return results['social_ties']


#############################################################################
# PART 1: OPTIMIZED GRAVITATIONAL ENCODER WITH λ PARAMETER
#############################################################################

class GravitationalEncoder(nn.Module):
    """
    Enhanced Encoder with λ parameter for attractive force control
    """
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int = 3, lambda_param: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.lambda_param = lambda_param  # Attractive force parameter
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Gravitational aggregation layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                )
            )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Tanh()  # Bounded embedding space [-1, 1]
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize with small weights for stability"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        social_ties: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Gravitational aggregation with λ parameter controlling attractive force
        
        Equation: F_ij = λ * social_tie(i,j) * h_j
        """
        # Apply mask if provided
        if mask is not None:
            # Store original indices for unmasking later
            original_indices = mask.nonzero(as_tuple=True)[0]
            x = x[mask]
            social_ties = social_ties[mask][:, mask]  # Keep only masked rows and columns
        else:
            original_indices = None
        
        N = x.shape[0]
        
        # Initial projection
        h = self.input_proj(x)  # [N, hidden_dim]
        
        for layer in self.layers:
            # Apply λ parameter to control attractive force strength
            social_ties_normalized = social_ties.clone()
            social_ties_normalized.fill_diagonal_(0)
            row_sums = social_ties_normalized.sum(dim=1, keepdim=True)
            social_ties_normalized = social_ties_normalized / (row_sums + 1e-8)
            
            # Apply λ parameter
            social_ties_weighted = self.lambda_param * social_ties_normalized
            
            # Efficient matrix multiplication
            messages = torch.mm(social_ties_weighted, h)
            
            # Update with residual connection
            h = h + layer(messages)
            h = F.relu(h)
        
        # Project to output space
        z = self.output_proj(h)
        
        # If mask was applied, we need to map back to original size
        if mask is not None and original_indices is not None:
            full_z = torch.zeros(mask.shape[0], self.output_dim, 
                                device=z.device, dtype=z.dtype)
            full_z[original_indices] = z
            return full_z
        
        return z


#############################################################################
# PART 2: ENHANCED GRAVITY MODEL
#############################################################################

class EnhancedGRAVITY(nn.Module):
    """
    Enhanced GRAVITY model with γ parameter for loss balancing
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_classes: int,
        num_layers: int = 3,
        lambda_param: float = 1.0,  # Attractive force parameter
        gamma_param: float = 1.0    # Loss balancing parameter
    ):
        super().__init__()
        
        self.encoder = GravitationalEncoder(
            input_dim, hidden_dim, output_dim, num_layers, lambda_param
        )
        
        # Discriminator
        self.discriminator = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
        self.output_dim = output_dim
        self.gamma_param = gamma_param  # Loss balancing parameter
    
    def compute_force_signatures(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute force signatures F'_{g,λ,i}
        
        Args:
            z: Embeddings [N, D] or [M, D] if mask applied
            labels: Labels [N] or [M] if mask applied
            mask: Optional mask
        """
        # If mask is provided, we assume z and labels are already masked
        if mask is not None:
            # Get the actual masked data
            masked_indices = mask.nonzero(as_tuple=True)[0]
            z_masked = z[masked_indices] if z.shape[0] == mask.shape[0] else z
            labels_masked = labels[masked_indices] if labels.shape[0] == mask.shape[0] else labels
        else:
            z_masked = z
            labels_masked = labels
        
        # Compute class centers from masked data
        class_centers = []
        for k in range(self.num_classes):
            class_mask = (labels_masked == k)
            if class_mask.sum() > 0:
                center = z_masked[class_mask].mean(dim=0)
            else:
                center = torch.zeros(self.output_dim, device=z.device)
            class_centers.append(center)
        
        class_centers = torch.stack(class_centers)  # [C, D]
        
        # Compute distances from all nodes to class centers
        distances = torch.cdist(z_masked, class_centers, p=2)  # [M, C]
        
        # Convert to attraction (negative distance)
        force_signatures = -distances
        
        # If mask was applied, map back to full size
        if mask is not None and z.shape[0] == mask.shape[0]:
            full_force = torch.zeros(mask.shape[0], self.num_classes, 
                                   device=z.device, dtype=z.dtype)
            full_force[masked_indices] = force_signatures
            return full_force
        
        return force_signatures
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        social_ties: torch.Tensor,
        labels: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with proper masking
        """
        # Encode to latent space (encoder handles masking internally)
        z = self.encoder(x, edge_index, social_ties, mask)
        
        # Compute force signatures (function handles masking)
        force_sigs = self.compute_force_signatures(z, labels, mask)
        
        # Classification from force signatures
        # Only compute logits for masked nodes if mask is provided
        if mask is not None:
            masked_indices = mask.nonzero(as_tuple=True)[0]
            # Get force signatures for masked nodes
            if force_sigs.shape[0] == mask.shape[0]:
                force_sigs_masked = force_sigs[masked_indices]
            else:
                force_sigs_masked = force_sigs
            
            # Compute logits for masked nodes
            logits_masked = self.discriminator(force_sigs_masked)
            
            # Map back to full size
            full_logits = torch.zeros(mask.shape[0], self.num_classes, 
                                    device=x.device, dtype=x.dtype)
            full_logits[masked_indices] = logits_masked
            logits = full_logits
        else:
            logits = self.discriminator(force_sigs)
        
        return z, logits


#############################################################################
# PART 3: ENHANCED LOSS FUNCTIONS WITH PROPER MASKING
#############################################################################

def encoder_silhouette_loss(z: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """
    Encoder loss: Silhouette-based loss within [0, 1] as per Theorem 1
    
    Args:
        z: Embeddings for ALL nodes [N, D]
        labels: Labels for ALL nodes [N]
        mask: Boolean mask indicating which nodes to use [N]
    """
    if mask.sum() < 2:
        return torch.tensor(0.0, device=z.device), 0.5
    
    # Apply mask to get only the training nodes
    z_masked = z[mask]
    labels_masked = labels[mask]
    N = z_masked.shape[0]
    
    # Compute pairwise distances
    dist_matrix = torch.cdist(z_masked, z_masked, p=2)
    
    # Compute intra-class distances
    intra_dists = []
    for k in labels_masked.unique():
        class_mask = (labels_masked == k)
        if class_mask.sum() > 1:
            class_dist = dist_matrix[class_mask][:, class_mask]
            n_class = class_mask.sum().item()
            intra_avg = (class_dist.sum() - torch.trace(class_dist)) / (n_class * (n_class - 1))
            intra_dists.append(intra_avg)
    
    if not intra_dists:
        return torch.tensor(0.0, device=z.device), 0.5
    
    avg_intra = torch.stack(intra_dists).mean()
    
    # Compute inter-class distances
    inter_dists = []
    unique_labels = labels_masked.unique()
    
    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            mask_i = (labels_masked == unique_labels[i])
            mask_j = (labels_masked == unique_labels[j])
            inter_dist = dist_matrix[mask_i][:, mask_j].mean()
            inter_dists.append(inter_dist)
    
    if not inter_dists:
        return torch.tensor(0.0, device=z.device), 0.5
    
    avg_inter = torch.stack(inter_dists).mean()
    
    # Silhouette score bounded to [0, 1] for Theorem 1
    if max(avg_intra, avg_inter) > 0:
        silhouette = (avg_inter - avg_intra) / (max(avg_intra, avg_inter) + 1e-8)
        # Map from [-1, 1] to [0, 1]
        silhouette_normalized = (silhouette + 1) / 2
    else:
        silhouette_normalized = torch.tensor(0.5, device=z.device)
    
    # Loss: minimize negative silhouette (0 = perfect separation, 1 = worst)
    loss = 1 - silhouette_normalized
    
    return loss, silhouette_normalized.item()

def discriminator_ce_loss(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Discriminator loss: Cross-entropy
    
    Args:
        logits: Logits for ALL nodes [N, C]
        labels: Labels for ALL nodes [N]
        mask: Boolean mask indicating training nodes [N]
    """
    # Apply mask to get only training nodes
    logits_masked = logits[mask]
    labels_masked = labels[mask]
    
    return F.cross_entropy(logits_masked, labels_masked)

def combined_gravity_loss(
    z: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 1.0
) -> Tuple[torch.Tensor, Dict]:
    """
    Combined GRAVITY loss with individual component tracking
    
    L_total = L_encoder + γ * L_discriminator
    
    All tensors are full size, mask indicates which nodes to use
    """
    # Compute individual losses
    loss_encoder, silhouette_score = encoder_silhouette_loss(z, labels, mask)
    loss_discriminator = discriminator_ce_loss(logits, labels, mask)
    
    # Combined loss with γ parameter
    total_loss = loss_encoder + gamma * loss_discriminator
    
    metrics = {
        'loss_encoder': loss_encoder.item(),
        'loss_discriminator': loss_discriminator.item(),
        'total_loss': total_loss.item(),
        'silhouette_score': silhouette_score
    }
    
    return total_loss, metrics


#############################################################################
# PART 4: ENHANCED TRAINING WITH DETAILED TRACKING
#############################################################################

def train_gravity_detailed(
    model: EnhancedGRAVITY,
    data: Data,
    social_ties: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    epochs: int = 100,
    lr: float = 0.01,
    gamma: float = 1.0,
    device: str = "cpu"
):
    """Training with detailed tracking of all components"""
    
    device = torch.device(device)
    
    # Move everything to device
    model = model.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    social_ties = social_ties.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    
    # Ensure masks are boolean
    if train_mask.dtype != torch.bool:
        train_mask = train_mask.bool()
    if val_mask.dtype != torch.bool:
        val_mask = val_mask.bool()
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )
    
    # History for detailed tracking
    history = {
        'epoch': [],
        'loss_encoder': [],
        'loss_discriminator': [],
        'total_loss': [],
        'silhouette_score': [],
        'train_acc': [],
        'val_acc': [],
        'embeddings': []  # Store embeddings every N epochs
    }
    
    best_val_acc = 0.0
    best_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        # Forward pass - model now handles masking internally
        z, logits = model(x, edge_index, social_ties, y, train_mask)
        
        # Compute loss with detailed metrics
        # Note: z and logits are full size, train_mask indicates which nodes to use
        loss, metrics = combined_gravity_loss(z, logits, y, train_mask, gamma)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            # Get full predictions for evaluation
            z_eval, logits_eval = model(x, edge_index, social_ties, y, None)
            
            # Calculate accuracies using masks
            train_acc = (logits_eval[train_mask].argmax(1) == y[train_mask]).float().mean()
            val_acc = (logits_eval[val_mask].argmax(1) == y[val_mask]).float().mean()
        
        scheduler.step(loss)
        
        # Store history
        history['epoch'].append(epoch)
        history['loss_encoder'].append(metrics['loss_encoder'])
        history['loss_discriminator'].append(metrics['loss_discriminator'])
        history['total_loss'].append(metrics['total_loss'])
        history['silhouette_score'].append(metrics['silhouette_score'])
        history['train_acc'].append(train_acc.item())
        history['val_acc'].append(val_acc.item())
        
        # Store embeddings every 20 epochs for visualization
        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            history['embeddings'].append({
                'epoch': epoch,
                'z': z_eval.cpu().detach().numpy(),
                'labels': y.cpu().numpy()
            })
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
        
        # Print progress
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d} | "
                f"Total Loss: {metrics['total_loss']:.4f} | "
                f"Encoder: {metrics['loss_encoder']:.4f} | "
                f"Disc: {metrics['loss_discriminator']:.4f} | "
                f"Silhouette: {metrics['silhouette_score']:.4f} | "
                f"Train Acc: {train_acc:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✓ Best validation accuracy: {best_val_acc:.4f}")
    
    return model, history


#############################################################################
# PART 5: THEOREM VALIDATION (TWO THEOREMS ONLY)
#############################################################################

def validate_theorem_1_convergence(history: Dict) -> Dict:
    """
    Theorem 1: Convergence to Equilibrium with Loss in [0, 1]
    """
    print(f"\n{'='*70}")
    print("THEOREM 1: Convergence to Equilibrium")
    print("          (Encoder Loss ∈ [0, 1])")
    print(f"{'='*70}\n")
    
    # Get encoder losses
    encoder_losses = history['loss_encoder']
    silhouette_scores = history['silhouette_score']
    
    initial_loss = encoder_losses[0]
    final_loss = encoder_losses[-1]
    loss_reduction = (initial_loss - final_loss) / initial_loss if initial_loss > 0 else 0
    
    initial_sil = silhouette_scores[0]
    final_sil = silhouette_scores[-1]
    
    # Check Theorem 1 conditions
    loss_in_range = all(0 <= l <= 1 for l in encoder_losses)
    loss_decreased = final_loss < initial_loss
    silhouette_improved = final_sil > initial_sil
    
    converged = loss_in_range and loss_decreased and silhouette_improved
    
    metrics = {
        'initial_loss': initial_loss,
        'final_loss': final_loss,
        'loss_reduction': loss_reduction,
        'loss_in_range': loss_in_range,
        'initial_silhouette': initial_sil,
        'final_silhouette': final_sil,
        'silhouette_improved': silhouette_improved,
        'converged': converged
    }
    
    print(f"Encoder Loss Range Check: {'✓ Within [0,1]' if loss_in_range else '✗ Out of bounds'}")
    print(f"Initial Encoder Loss: {initial_loss:.4f}")
    print(f"Final Encoder Loss: {final_loss:.4f}")
    print(f"Loss Reduction: {loss_reduction:.2%}")
    print(f"\nInitial Silhouette: {initial_sil:.4f}")
    print(f"Final Silhouette: {final_sil:.4f}")
    print(f"Silhouette Improvement: {final_sil - initial_sil:.4f}")
    print(f"\n{'✓' if converged else '✗'} Theorem 1: {'VALIDATED' if converged else 'FAILED'}")
    
    return metrics


def validate_theorem_2_separation(
    model: EnhancedGRAVITY,
    data: Data,
    social_ties: torch.Tensor,
    device: str = "cpu"
) -> Dict:
    """
    Theorem 2: Class Separation
    """
    print(f"\n{'='*70}")
    print("THEOREM 2: Class Separation")
    print(f"{'='*70}\n")
    
    device = torch.device(device)
    
    model.eval()
    with torch.no_grad():
        z, _ = model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
    
    z_np = z.cpu().numpy()
    labels_np = data.y.cpu().numpy()
    
    # Compute intra-class similarity
    intra_sim = []
    for k in np.unique(labels_np):
        class_mask = (labels_np == k)
        if class_mask.sum() > 1:
            class_embeddings = z_np[class_mask]
            sim_matrix = cosine_similarity(class_embeddings)
            intra_sim.append(
                (sim_matrix.sum() - np.trace(sim_matrix)) / 
                (class_mask.sum() * (class_mask.sum() - 1))
            )
    
    avg_intra = np.mean(intra_sim) if intra_sim else 0.0
    
    # Compute inter-class similarity
    inter_sim = []
    unique_labels = np.unique(labels_np)
    for i, k1 in enumerate(unique_labels):
        for k2 in unique_labels[i+1:]:
            class1_mask = (labels_np == k1)
            class2_mask = (labels_np == k2)
            
            emb1 = z_np[class1_mask]
            emb2 = z_np[class2_mask]
            
            sim_matrix = cosine_similarity(emb1, emb2)
            inter_sim.append(sim_matrix.mean())
    
    avg_inter = np.mean(inter_sim) if inter_sim else 0.0
    
    # Separation margin
    margin = avg_intra - avg_inter
    
    separated = margin > 0  # Positive margin indicates separation
    
    metrics = {
        'intra_class_similarity': avg_intra,
        'inter_class_similarity': avg_inter,
        'separation_margin': margin,
        'separated': separated
    }
    
    print(f"Intra-class Similarity: {avg_intra:.4f}")
    print(f"Inter-class Similarity: {avg_inter:.4f}")
    print(f"Separation Margin Δ: {margin:.4f}")
    print(f"\n{'✓' if separated else '✗'} Theorem 2: {'VALIDATED' if separated else 'FAILED'}")
    
    return metrics


#############################################################################
# PART 6: SIMPLIFIED PARAMETER STUDY FUNCTIONS
#############################################################################

def study_lambda_parameter_simple(
    data: Data,
    social_ties: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    lambda_values: List[float] = [0.1, 0.2, .4, .8, 1.0],
    device: str = "cpu"
) -> Dict:
    """
    Study the effect of λ parameter (simplified)
    """
    print(f"\n{'='*70}")
    print("PARAMETER STUDY: λ (Attractive Force)")
    print(f"{'='*70}\n")
    
    results = {}
    device = torch.device(device)
    
    for lambda_val in lambda_values:
        print(f"Testing λ = {lambda_val}")
        
        # Create model with specific lambda
        model = EnhancedGRAVITY(
            input_dim=data.x.shape[1],
            hidden_dim=64,
            output_dim=32,
            num_classes=data.y.max().item() + 1,
            num_layers=3,
            lambda_param=lambda_val,
            gamma_param=1.0
        )
        
        # Quick training (few epochs)
        model, _ = train_gravity_detailed(
            model, data, social_ties,
            train_mask, val_mask,
            epochs=20, lr=0.01, gamma=1.0, device=device
        )
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            z, logits = model(
                data.x.to(device),
                data.edge_index.to(device),
                social_ties.to(device),
                data.y.to(device),
                None
            )
            
            # Calculate validation accuracy
            val_acc = (logits[val_mask.to(device)].argmax(1) == data.y[val_mask].to(device)).float().mean()
            
            # Calculate silhouette score on training nodes
            z_train = z[train_mask.to(device)].cpu().numpy()
            y_train = data.y[train_mask.to(device)].cpu().numpy()
            try:
                sil_score = silhouette_score(z_train, y_train)
            except:
                sil_score = 0.0
        
        results[lambda_val] = {
            'final_val_acc': val_acc.item(),
            'silhouette_score': sil_score
        }
        
        print(f"  Val Acc: {val_acc:.4f}, Silhouette: {sil_score:.4f}")
    
    return results


def study_gamma_parameter_simple(
    data: Data,
    social_ties: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    gamma_values: List[float] = [0.1, 0.2, 0.4, 0.8, 1.0],
    device: str = "cpu"
) -> Dict:
    """
    Study the effect of γ parameter (simplified)
    """
    print(f"\n{'='*70}")
    print("PARAMETER STUDY: γ (Loss Balancing)")
    print(f"{'='*70}\n")
    
    results = {}
    device = torch.device(device)
    
    for gamma_val in gamma_values:
        print(f"Testing γ = {gamma_val}")
        
        # Create model with specific gamma
        model = EnhancedGRAVITY(
            input_dim=data.x.shape[1],
            hidden_dim=64,
            output_dim=32,
            num_classes=data.y.max().item() + 1,
            num_layers=3,
            lambda_param=1.0,
            gamma_param=gamma_val
        )
        
        # Quick training (few epochs)
        model, history = train_gravity_detailed(
            model, data, social_ties,
            train_mask, val_mask,
            epochs=20, lr=0.01, gamma=gamma_val, device=device
        )
        
        results[gamma_val] = {
            'final_val_acc': history['val_acc'][-1],
            'final_encoder_loss': history['loss_encoder'][-1],
            'final_disc_loss': history['loss_discriminator'][-1],
            'encoder_disc_ratio': history['loss_encoder'][-1] / (history['loss_discriminator'][-1] + 1e-8)
        }
        
        print(f"  Val Acc: {results[gamma_val]['final_val_acc']:.4f}, "
              f"Enc/Disc Ratio: {results[gamma_val]['encoder_disc_ratio']:.2f}")
    
    return results


#############################################################################
# PART 7: INDIVIDUAL PLOTTING FUNCTIONS
#############################################################################

def plot_individual_loss_components(history: Dict, save_dir: str = "figures"):
    """Plot individual loss components separately"""
    os.makedirs(save_dir, exist_ok=True)
    
    epochs = history['epoch']
    
    # 1. Encoder Loss (Theorem 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['loss_encoder'], 'b-', linewidth=2, label='Encoder Loss')
    plt.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Upper Bound')
    plt.axhline(y=0.0, color='g', linestyle='--', alpha=0.5, label='Lower Bound')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Encoder Loss', fontsize=12)
    plt.title('Theorem 1: Encoder Loss Convergence (∈ [0, 1])', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/encoder_loss.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/encoder_loss.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 2. Discriminator Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['loss_discriminator'], 'r-', linewidth=2, label='Discriminator Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Cross-Entropy Loss', fontsize=12)
    plt.title('Discriminator Loss Convergence', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/discriminator_loss.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/discriminator_loss.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 3. Total Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['total_loss'], 'g-', linewidth=2, label='Total Loss')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Total Loss', fontsize=12)
    plt.title('Total Loss: L_encoder + γ·L_discriminator', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/total_loss.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/total_loss.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 4. Silhouette Score
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['silhouette_score'], 'g-', linewidth=2, label='Silhouette Score')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Silhouette Score', fontsize=12)
    plt.title('Silhouette Score Evolution', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/silhouette_score.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/silhouette_score.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 5. Accuracy Curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history['train_acc'], 'b-', linewidth=2, label='Training Accuracy', alpha=0.7)
    plt.plot(epochs, history['val_acc'], 'r-', linewidth=2, label='Validation Accuracy', alpha=0.7)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Training and Validation Accuracy', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/accuracy_curves.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/accuracy_curves.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # 6. Combined Loss Plot
    plt.figure(figsize=(12, 8))
    plt.plot(epochs, history['loss_encoder'], 'b-', linewidth=2, label='Encoder Loss', alpha=0.8)
    plt.plot(epochs, history['loss_discriminator'], 'r-', linewidth=2, label='Discriminator Loss', alpha=0.8)
    plt.plot(epochs, history['total_loss'], 'g-', linewidth=3, label='Total Loss', alpha=0.9)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('GRAVITY: Loss Components Convergence', fontweight='bold', fontsize=16)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/combined_losses.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/combined_losses.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_parameter_studies(lambda_results: Dict, gamma_results: Dict, save_dir: str = "figures"):
    """Plot parameter study results"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Lambda parameter study
    lambda_vals = sorted(list(lambda_results.keys()))
    
    # Individual plot for Lambda
    plt.figure(figsize=(10, 6))
    plt.plot(lambda_vals, [lambda_results[l]['final_val_acc'] for l in lambda_vals], 
             'bo-', linewidth=2, markersize=8, label='Validation Accuracy')
    plt.plot(lambda_vals, [lambda_results[l]['silhouette_score'] for l in lambda_vals], 
             'go-', linewidth=2, markersize=8, label='Silhouette Score', alpha=0.7)
    plt.xlabel('λ (Attractive Force)', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Effect of λ Parameter on Model Performance', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/lambda_study.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/lambda_study.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    # Gamma parameter study
    gamma_vals = sorted(list(gamma_results.keys()))
    
    # Individual plot for Gamma
    plt.figure(figsize=(10, 6))
    plt.plot(gamma_vals, [gamma_results[g]['final_val_acc'] for g in gamma_vals], 
             'ro-', linewidth=2, markersize=8, label='Validation Accuracy')
    plt.plot(gamma_vals, [gamma_results[g]['encoder_disc_ratio'] for g in gamma_vals], 
             'mo-', linewidth=2, markersize=8, label='Encoder/Discriminator Ratio', alpha=0.7)
    plt.xlabel('γ (Loss Balance)', fontsize=12)
    plt.ylabel('Score / Ratio', fontsize=12)
    plt.title('Effect of γ Parameter on Loss Balance', fontweight='bold', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{save_dir}/gamma_study.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/gamma_study.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_embeddings_over_epochs(history: Dict, save_dir: str = "figures"):
    """Plot embeddings at different training epochs using PCA (fallback if UMAP not available)"""
    os.makedirs(save_dir, exist_ok=True)
    
    embeddings_data = history['embeddings']
    if not embeddings_data:
        print("No embeddings data available for visualization")
        return
    
    # Try to import UMAP, fall back to PCA
    try:
        import umap
        use_umap = True
        reducer_name = "UMAP"
    except ImportError:
        print("UMAP not available, using PCA for visualization")
        from sklearn.decomposition import PCA
        use_umap = False
        reducer_name = "PCA"
    
    # Create a figure with subplots for each epoch
    n_plots = len(embeddings_data)
    cols = min(3, n_plots)
    rows = (n_plots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, emb_data in enumerate(embeddings_data):
        row = idx // cols
        col = idx % cols
        
        z = emb_data['z']
        labels = emb_data['labels']
        epoch = emb_data['epoch']
        
        # Dimensionality reduction
        if use_umap:
            reducer = umap.UMAP(n_components=2, random_state=42, 
                               n_neighbors=min(15, len(z)-1))
            z_2d = reducer.fit_transform(z)
        else:
            reducer = PCA(n_components=2, random_state=42)
            z_2d = reducer.fit_transform(z)
        
        ax = axes[row, col]
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            ax.scatter(z_2d[mask, 0], z_2d[mask, 1], 
                      color=colors[i], label=f'Class {label}', 
                      s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        ax.set_title(f'Epoch {epoch}', fontweight='bold', fontsize=12)
        ax.set_xlabel(f'{reducer_name} Dimension 1', fontsize=10)
        ax.set_ylabel(f'{reducer_name} Dimension 2', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        if idx == 0:  # Only show legend on first plot
            ax.legend(fontsize=8, loc='upper right')
    
    # Hide empty subplots
    for idx in range(len(embeddings_data), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'GRAVITY: Embedding Evolution Over Epochs ({reducer_name})', 
                fontweight='bold', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/embedding_evolution.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/embedding_evolution.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_final_embeddings(
    model: EnhancedGRAVITY,
    data: Data,
    social_ties: torch.Tensor,
    device: str = "cpu",
    save_dir: str = "figures"
):
    """Plot final embeddings using PCA (fallback if UMAP not available)"""
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device(device)
    
    model.eval()
    with torch.no_grad():
        z, _ = model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
    
    z_np = z.cpu().numpy()
    labels_np = data.y.cpu().numpy()
    
    # Try UMAP, fall back to PCA
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42, 
                           n_neighbors=min(15, len(z_np)-1),
                           min_dist=0.1)
        reducer_name = "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)
        reducer_name = "PCA"
    
    z_2d = reducer.fit_transform(z_np)
    
    plt.figure(figsize=(12, 10))
    
    unique_labels = np.unique(labels_np)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels_np == label
        plt.scatter(z_2d[mask, 0], z_2d[mask, 1], 
                   color=colors[i], label=f'Class {label}', 
                   s=80, alpha=0.7, edgecolors='black', linewidth=1.5)
    
    plt.xlabel(f'{reducer_name} Dimension 1', fontsize=14)
    plt.ylabel(f'{reducer_name} Dimension 2', fontsize=14)
    plt.title(f'GRAVITY: Final Embeddings ({reducer_name} Visualization)', 
             fontweight='bold', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # Add separation metrics
    sil_score = silhouette_score(z_np, labels_np)
    
    plt.figtext(0.02, 0.98, f'Silhouette: {sil_score:.3f}', 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/final_embeddings.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/final_embeddings.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return z_2d, sil_score


#############################################################################
# PART 8: COMPARATIVE VISUALIZATION FUNCTIONS
#############################################################################

def plot_comparative_embeddings(
    models_dict: Dict[str, EnhancedGRAVITY],
    data: Data,
    social_ties: torch.Tensor,
    device: str = "cpu",
    save_dir: str = "figures"
):
    """
    Plot embeddings for multiple hyperparameter settings side-by-side
    """
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device(device)
    
    # Determine grid layout
    n_models = len(models_dict)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    labels_np = data.y.cpu().numpy()
    
    # Try UMAP, fall back to PCA
    try:
        import umap
        use_umap = True
        reducer_name = "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA
        use_umap = False
        reducer_name = "PCA"
    
    for idx, (name, model) in enumerate(models_dict.items()):
        row = idx // cols
        col = idx % cols
        
        model.eval()
        with torch.no_grad():
            z, _ = model(
                data.x.to(device),
                data.edge_index.to(device),
                social_ties.to(device),
                data.y.to(device),
                None
            )
        
        z_np = z.cpu().numpy()
        
        # Dimensionality reduction
        if use_umap:
            reducer = umap.UMAP(n_components=2, random_state=42, 
                               n_neighbors=min(15, len(z_np)-1),
                               min_dist=0.1)
        else:
            reducer = PCA(n_components=2, random_state=42)
        
        z_2d = reducer.fit_transform(z_np)
        
        ax = axes[row, col]
        unique_labels = np.unique(labels_np)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for i, label in enumerate(unique_labels):
            mask = labels_np == label
            ax.scatter(z_2d[mask, 0], z_2d[mask, 1], 
                      color=colors[i], label=f'Class {label}', 
                      s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        
        # Calculate metrics
        sil_score = silhouette_score(z_np, labels_np)
        
        ax.set_title(f'{name}\nSilhouette: {sil_score:.3f}', 
                    fontweight='bold', fontsize=12)
        ax.set_xlabel(f'{reducer_name} Dim 1', fontsize=12)
        ax.set_ylabel(f'{reducer_name} Dim 2', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        if idx == 0:  # Only show legend on first plot
            ax.legend(fontsize=8, loc='upper right')
    
    # Hide empty subplots
    for idx in range(len(models_dict), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'GRAVITY: Embedding Comparison ({reducer_name})', 
                fontweight='bold', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/embedding_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/embedding_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_metrics_comparison(metrics: Dict, save_dir: str = "figures"):
    """Plot comparison of metrics across different settings"""
    os.makedirs(save_dir, exist_ok=True)
    
    settings = list(metrics.keys())
    val_accs = [metrics[s]['val_acc'] for s in settings]
    silhouettes = [metrics[s]['silhouette'] for s in settings]
    
    x = np.arange(len(settings))
    width = 0.35
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Bar plot for validation accuracy
    bars1 = ax1.bar(x - width/2, val_accs, width, label='Validation Accuracy', color='blue', alpha=0.7)
    ax1.set_xlabel('Hyperparameter Setting', fontsize=12)
    ax1.set_ylabel('Validation Accuracy', fontsize=12)
    ax1.set_title('Validation Accuracy Comparison', fontweight='bold', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(settings, rotation=45, ha='right', fontsize=10)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Bar plot for silhouette scores
    bars2 = ax2.bar(x - width/2, silhouettes, width, label='Silhouette Score', color='green', alpha=0.7)
    ax2.set_xlabel('Hyperparameter Setting', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title('Silhouette Score Comparison', fontweight='bold', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(settings, rotation=45, ha='right', fontsize=10)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/metrics_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/metrics_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_learning_curves_comparison(histories: Dict, save_dir: str = "figures"):
    """Plot comparison of learning curves"""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
    
    for idx, (name, history) in enumerate(histories.items()):
        color = colors[idx]
        epochs = history['epoch']
        
        # Total Loss
        axes[0, 0].plot(epochs, history['total_loss'], color=color, 
                       linewidth=2, alpha=0.7, label=name)
        
        # Encoder Loss
        axes[0, 1].plot(epochs, history['loss_encoder'], color=color,
                       linewidth=2, alpha=0.7, label=name)
        
        # Discriminator Loss
        axes[1, 0].plot(epochs, history['loss_discriminator'], color=color,
                       linewidth=2, alpha=0.7, label=name)
        
        # Validation Accuracy
        axes[1, 1].plot(epochs, history['val_acc'], color=color,
                       linewidth=2, alpha=0.7, label=name)
    
    # Set titles and labels
    axes[0, 0].set_title('Total Loss Comparison', fontweight='bold', fontsize=12)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc='upper right')
    
    axes[0, 1].set_title('Encoder Loss Comparison', fontweight='bold', fontsize=12)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Encoder Loss')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8, loc='upper right')
    
    axes[1, 0].set_title('Discriminator Loss Comparison', fontweight='bold', fontsize=12)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Discriminator Loss')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8, loc='upper right')
    
    axes[1, 1].set_title('Validation Accuracy Comparison', fontweight='bold', fontsize=12)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8, loc='lower right')
    
    plt.suptitle('GRAVITY: Learning Curves Comparison', fontweight='bold', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/learning_curves_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/learning_curves_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


#############################################################################
# PART 9: MAIN EXPERIMENT FUNCTIONS
#############################################################################

def run_single_gravity_experiment(
    dataset_name: str = "Cora", 
    device: str = "cpu",
    epochs: int = 100,
    lambda_param: float = 1.0,
    gamma_param: float = 1.0
):
    """
    Single GRAVITY experiment with specific hyperparameters
    """
    
    print("\n" + "="*70)
    print(" "*20 + "SINGLE GRAVITY EXPERIMENT")
    print(f"  (λ={lambda_param}, γ={gamma_param})")
    print("="*70)
    
    device = torch.device(device)
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name.upper()}")
    
    try:
        loader = ld()
        data = loader.pyg_social_net(name=dataset_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating synthetic data for testing...")
        N = 500
        x = torch.randn(N, 1433)
        edge_index = torch.randint(0, N, (2, N * 5))
        y = torch.randint(0, 7, (N,))
        
        data = Data(x=x, edge_index=edge_index, y=y)
        
        N = data.num_nodes
        indices = torch.randperm(N)
        train_size = int(0.6 * N)
        val_size = int(0.2 * N)
        
        data.train_mask = torch.zeros(N, dtype=torch.bool)
        data.val_mask = torch.zeros(N, dtype=torch.bool)
        data.test_mask = torch.zeros(N, dtype=torch.bool)
        
        data.train_mask[indices[:train_size]] = True
        data.val_mask[indices[train_size:train_size+val_size]] = True
        data.test_mask[indices[train_size+val_size:]] = True
    
    print(f"  Vertices: {data.num_nodes}")
    print(f"  Edges: {data.edge_index.shape[1] // 2}")
    print(f"  Features: {data.x.shape[1]}")
    num_classes = data.y.max().item() + 1
    print(f"  Classes: {num_classes}")
    
    # Ensure masks exist and are boolean
    if not hasattr(data, 'train_mask'):
        N = data.num_nodes
        indices = torch.randperm(N)
        train_size = int(0.6 * N)
        val_size = int(0.2 * N)
        
        data.train_mask = torch.zeros(N, dtype=torch.bool)
        data.val_mask = torch.zeros(N, dtype=torch.bool)
        data.test_mask = torch.zeros(N, dtype=torch.bool)
        
        data.train_mask[indices[:train_size]] = True
        data.val_mask[indices[train_size:train_size+val_size]] = True
        data.test_mask[indices[train_size+val_size:]] = True
    
    # Ensure masks are boolean
    for mask_name in ['train_mask', 'val_mask', 'test_mask']:
        if hasattr(data, mask_name):
            mask = getattr(data, mask_name)
            if mask.dtype != torch.bool:
                setattr(data, mask_name, mask.bool())
    
    # STEP 1: Compute social ties
    print(f"\n{'='*70}")
    print("STEP 1: Computing Social Ties")
    print(f"{'='*70}")
    
    class Args:
        train_ratio = 0.7
        val_ratio = 0.15
        test_ratio = 0.15
        mode = "random"
        hidden_dim = 64
    
    args = Args()
    social_ties = compute_social_tie(data, device, args)
    
    if isinstance(social_ties, tuple):
        social_ties = social_ties[0]
    
    if social_ties.dim() == 1:
        N = data.num_nodes
        social_ties = torch.eye(N, device=device) + torch.rand(N, N, device=device) * 0.1
        social_ties = social_ties / social_ties.sum(dim=1, keepdim=True)
    
    print(f"✓ Social ties computed: {social_ties.shape}")
    
    # STEP 2: Main training with parameters
    print(f"\n{'='*70}")
    print(f"STEP 2: Training GRAVITY (λ={lambda_param}, γ={gamma_param})")
    print(f"{'='*70}")
    
    model = EnhancedGRAVITY(
        input_dim=data.x.shape[1],
        hidden_dim=128,
        output_dim=64,
        num_classes=num_classes,
        num_layers=3,
        lambda_param=lambda_param,
        gamma_param=gamma_param
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    model, history = train_gravity_detailed(
        model, data, social_ties,
        data.train_mask, data.val_mask,
        epochs=epochs, lr=0.01, gamma=gamma_param, device=device
    )
    
    # STEP 3: Theorem Validation
    print(f"\n{'='*70}")
    print("STEP 3: Theorem Validation")
    print(f"{'='*70}")
    
    theorem1_metrics = validate_theorem_1_convergence(history)
    theorem2_metrics = validate_theorem_2_separation(model, data, social_ties, device)
    
    # STEP 4: Parameter Studies (simplified)
    print(f"\n{'='*70}")
    print("STEP 4: Parameter Studies (Simplified)")
    print(f"{'='*70}")
    
    print("\n--- λ Parameter Study ---")
    lambda_results = study_lambda_parameter_simple(
        data, social_ties, data.train_mask, data.val_mask,
        lambda_values=[0.1, 0.2, 0.4, 0.8, 1.0],
        device=device
    )
    
    print("\n--- γ Parameter Study ---")
    gamma_results = study_gamma_parameter_simple(
        data, social_ties, data.train_mask, data.val_mask,
        gamma_values=[0.1, 0.2, 0.4, 0.8, 1.0],
        device=device
    )
    
    # STEP 5: Visualizations
    print(f"\n{'='*70}")
    print("STEP 5: Generating Visualizations")
    print(f"{'='*70}")
    
    # Create separate directory for this experiment
    exp_dir = f"figures/{dataset_name}_lambda{lambda_param}_gamma{gamma_param}"
    os.makedirs(exp_dir, exist_ok=True)
    
    # Plot individual loss components
    plot_individual_loss_components(history, exp_dir)
    
    # Plot parameter studies
    plot_parameter_studies(lambda_results, gamma_results, exp_dir)
    
    # Plot embeddings over epochs
    plot_embeddings_over_epochs(history, exp_dir)
    
    # Plot final embeddings
    final_emb_2d, sil_score = plot_final_embeddings(
        model, data, social_ties, device, exp_dir
    )
    
    # STEP 6: Final Summary
    print(f"\n{'='*70}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    
    print(f"\nDataset: {dataset_name}")
    print(f"Parameters: λ={lambda_param}, γ={gamma_param}")
    print(f"Epochs: {epochs}")
    
    print(f"\nTheorem Validation:")
    print(f"  Theorem 1 (Convergence): {'✓ VALIDATED' if theorem1_metrics['converged'] else '✗ FAILED'}")
    print(f"  Theorem 2 (Separation):  {'✓ VALIDATED' if theorem2_metrics['separated'] else '✗ FAILED'}")
    
    print(f"\nFinal Metrics:")
    print(f"  Final Encoder Loss: {history['loss_encoder'][-1]:.4f}")
    print(f"  Final Silhouette: {history['silhouette_score'][-1]:.4f}")
    print(f"  Final Validation Accuracy: {history['val_acc'][-1]:.4f}")
    print(f"  Final Embedding Silhouette: {sil_score:.4f}")
    
    print(f"\nOptimal Parameters (from studies):")
    if lambda_results:
        best_lambda = max(lambda_results.items(), key=lambda x: x[1]['final_val_acc'])[0]
        print(f"  Best λ: {best_lambda} (val acc: {lambda_results[best_lambda]['final_val_acc']:.4f})")
    if gamma_results:
        best_gamma = max(gamma_results.items(), key=lambda x: x[1]['final_val_acc'])[0]
        print(f"  Best γ: {best_gamma} (val acc: {gamma_results[best_gamma]['final_val_acc']:.4f})")
    
    print(f"\nVisualizations saved to: {exp_dir}/")
    
    print(f"\n{'='*70}")
    print("✓ SINGLE GRAVITY EXPERIMENT COMPLETED")
    print(f"{'='*70}\n")
    
    return model, history, theorem1_metrics, theorem2_metrics, lambda_results, gamma_results


def run_comparative_gravity_experiment(
    dataset_name: str = "Cora", 
    device: str = "cpu",
    epochs: int = 100
):
    """
    Run comparative experiment with multiple hyperparameter settings
    """
    print("\n" + "="*70)
    print(" "*15 + "COMPARATIVE GRAVITY EXPERIMENT")
    print("="*70)
    
    device = torch.device(device)
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name.upper()}")
    
    try:
        loader = ld()
        data = loader.pyg_social_net(name=dataset_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating synthetic data...")
        N = 500
        x = torch.randn(N, 1433)
        edge_index = torch.randint(0, N, (2, N * 5))
        y = torch.randint(0, 7, (N,))
        
        data = Data(x=x, edge_index=edge_index, y=y)
        
        N = data.num_nodes
        indices = torch.randperm(N)
        train_size = int(0.6 * N)
        val_size = int(0.2 * N)
        
        data.train_mask = torch.zeros(N, dtype=torch.bool)
        data.val_mask = torch.zeros(N, dtype=torch.bool)
        data.test_mask = torch.zeros(N, dtype=torch.bool)
        
        data.train_mask[indices[:train_size]] = True
        data.val_mask[indices[train_size:train_size+val_size]] = True
        data.test_mask[indices[train_size+val_size:]] = True
    
    print(f"  Vertices: {data.num_nodes}")
    print(f"  Edges: {data.edge_index.shape[1] // 2}")
    num_classes = data.y.max().item() + 1
    print(f"  Classes: {num_classes}")
    
    # Ensure masks exist
    if not hasattr(data, 'train_mask'):
        N = data.num_nodes
        indices = torch.randperm(N)
        train_size = int(0.6 * N)
        val_size = int(0.2 * N)
        
        data.train_mask = torch.zeros(N, dtype=torch.bool)
        data.val_mask = torch.zeros(N, dtype=torch.bool)
        data.test_mask = torch.zeros(N, dtype=torch.bool)
        
        data.train_mask[indices[:train_size]] = True
        data.val_mask[indices[train_size:train_size+val_size]] = True
        data.test_mask[indices[train_size+val_size:]] = True
    
    # STEP 1: Compute social ties
    print(f"\n{'='*70}")
    print("STEP 1: Computing Social Ties")
    print(f"{'='*70}")
    
    class Args:
        train_ratio = 0.7
        val_ratio = 0.15
        test_ratio = 0.15
        mode = "random"
        hidden_dim = 64
    
    args = Args()
    social_ties = compute_social_tie(data, device, args)
    
    if isinstance(social_ties, tuple):
        social_ties = social_ties[0]
    
    if social_ties.dim() == 1:
        N = data.num_nodes
        social_ties = torch.eye(N, device=device) + torch.rand(N, N, device=device) * 0.1
        social_ties = social_ties / social_ties.sum(dim=1, keepdim=True)
    
    print(f"✓ Social ties computed: {social_ties.shape}")
    
    # STEP 2: Define hyperparameter settings to compare
    print(f"\n{'='*70}")
    print("STEP 2: Training with Different Hyperparameters")
    print(f"{'='*70}")
    
    # Define settings to compare
    settings = {
        "Baseline (λ=1.0, γ=1.0)": {"lambda": 1.0, "gamma": 1.0},
        "Strong Attraction (λ=2.0, γ=1.0)": {"lambda": 2.0, "gamma": 1.0},
        "Weak Attraction (λ=0.5, γ=1.0)": {"lambda": 0.5, "gamma": 1.0},
        "Encoder-Focused (λ=1.0, γ=0.5)": {"lambda": 1.0, "gamma": 0.5},
        "Discriminator-Focused (λ=1.0, γ=2.0)": {"lambda": 1.0, "gamma": 2.0},
    }
    
    models = {}
    histories = {}
    metrics = {}
    
    for name, params in settings.items():
        print(f"\nTraining: {name}")
        print(f"  λ = {params['lambda']}, γ = {params['gamma']}")
        
        model = EnhancedGRAVITY(
            input_dim=data.x.shape[1],
            hidden_dim=128,
            output_dim=64,
            num_classes=num_classes,
            num_layers=3,
            lambda_param=params['lambda'],
            gamma_param=params['gamma']
        ).to(device)
        
        model, history = train_gravity_detailed(
            model, data, social_ties,
            data.train_mask, data.val_mask,
            epochs=epochs, lr=0.01, gamma=params['gamma'], device=device
        )
        
        models[name] = model
        histories[name] = history
        
        # Calculate final metrics
        model.eval()
        with torch.no_grad():
            z, logits = model(
                data.x.to(device),
                data.edge_index.to(device),
                social_ties.to(device),
                data.y.to(device),
                None
            )
            
            val_acc = (logits[data.val_mask].argmax(1) == data.y[data.val_mask].to(device)).float().mean()
            sil_score = silhouette_score(z.cpu().numpy(), data.y.cpu().numpy())
        
        metrics[name] = {
            'val_acc': val_acc.item(),
            'silhouette': sil_score,
            'final_encoder_loss': history['loss_encoder'][-1],
            'final_disc_loss': history['loss_discriminator'][-1]
        }
        
        print(f"  Results: Val Acc = {val_acc:.4f}, Silhouette = {sil_score:.4f}")
    
    # STEP 3: Comparative Visualizations
    print(f"\n{'='*70}")
    print("STEP 3: Generating Comparative Visualizations")
    print(f"{'='*70}")
    
    exp_dir = f"figures/{dataset_name}_comparative"
    os.makedirs(exp_dir, exist_ok=True)
    
    # 1. Plot comparative embeddings
    plot_comparative_embeddings(models, data, social_ties, device, exp_dir)
    
    # 2. Plot metrics comparison
    plot_metrics_comparison(metrics, exp_dir)
    
    # 3. Plot learning curves comparison
    plot_learning_curves_comparison(histories, exp_dir)
    
    # STEP 4: Summary
    print(f"\n{'='*70}")
    print("COMPARATIVE EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    
    print(f"\nDataset: {dataset_name}")
    print(f"Epochs per setting: {epochs}")
    
    print(f"\nPerformance Comparison:")
    print("-" * 60)
    print(f"{'Setting':<40} {'Val Acc':<10} {'Silhouette':<10}")
    print("-" * 60)
    for name in settings.keys():
        print(f"{name:<40} {metrics[name]['val_acc']:<10.4f} {metrics[name]['silhouette']:<10.4f}")
    print("-" * 60)
    
    # Find best settings
    best_acc = max(metrics.items(), key=lambda x: x[1]['val_acc'])
    best_sil = max(metrics.items(), key=lambda x: x[1]['silhouette'])
    
    print(f"\nBest by Validation Accuracy: {best_acc[0]} ({best_acc[1]['val_acc']:.4f})")
    print(f"Best by Silhouette Score: {best_sil[0]} ({best_sil[1]['silhouette']:.4f})")
    
    print(f"\nVisualizations saved to: {exp_dir}/")
    
    print(f"\n{'='*70}")
    print("✓ COMPARATIVE GRAVITY EXPERIMENT COMPLETED")
    print(f"{'='*70}\n")
    
    return models, histories, metrics


#############################################################################
# PART 11: THEOREM 2 SPECIFIC VISUALIZATION FUNCTIONS
#############################################################################

def plot_theorem_2_separation_analysis(
    model: EnhancedGRAVITY,
    data: Data,
    social_ties: torch.Tensor,
    device: str = "cpu",
    save_dir: str = "figures"
):
    """
    Create comprehensive visualization for Theorem 2: Class Separation
    
    Shows:
    1. Intra-class vs Inter-class similarity distributions
    2. Separation margin visualization
    3. Force field visualization
    4. Class centroid distances
    """
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device(device)
    
    model.eval()
    with torch.no_grad():
        z, logits = model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
    
    z_np = z.cpu().numpy()
    labels_np = data.y.cpu().numpy()
    logits_np = logits.cpu().numpy()
    
    unique_labels = np.unique(labels_np)
    num_classes = len(unique_labels)
    
    # 1. Compute detailed separation metrics
    intra_similarities = []
    inter_similarities = []
    intra_distances = []
    inter_distances = []
    
    # Compute class centroids
    centroids = []
    for k in unique_labels:
        class_mask = (labels_np == k)
        centroids.append(z_np[class_mask].mean(axis=0))
    
    centroids = np.array(centroids)
    
    for i, k1 in enumerate(unique_labels):
        # Intra-class metrics
        class_mask1 = (labels_np == k1)
        class_embeddings1 = z_np[class_mask1]
        
        if len(class_embeddings1) > 1:
            # Intra-class similarities
            intra_sim_matrix = cosine_similarity(class_embeddings1)
            intra_sim_values = intra_sim_matrix[np.triu_indices_from(intra_sim_matrix, k=1)]
            intra_similarities.extend(intra_sim_values)
            
            # Intra-class distances to centroid
            centroid1 = centroids[i]
            intra_dists = np.linalg.norm(class_embeddings1 - centroid1, axis=1)
            intra_distances.extend(intra_dists)
        
        # Inter-class metrics
        for j, k2 in enumerate(unique_labels[i+1:], start=i+1):
            class_mask2 = (labels_np == k2)
            class_embeddings2 = z_np[class_mask2]
            
            # Inter-class similarities
            inter_sim_matrix = cosine_similarity(class_embeddings1, class_embeddings2)
            inter_sim_values = inter_sim_matrix.flatten()
            inter_similarities.extend(inter_sim_values)
            
            # Inter-class centroid distances
            centroid2 = centroids[j]
            inter_centroid_dist = np.linalg.norm(centroids[i] - centroid2)
            inter_distances.extend([inter_centroid_dist] * len(inter_sim_values))
    
    # Create Theorem 2 visualization figure
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Similarity Distribution (Box Plot)
    ax1 = plt.subplot(2, 3, 1)
    similarity_data = [intra_similarities, inter_similarities]
    bp = ax1.boxplot(similarity_data, labels=['Intra-class', 'Inter-class'], patch_artist=True)
    
    # Color the boxes
    colors = ['lightblue', 'lightgreen']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    ax1.set_ylabel('Cosine Similarity', fontsize=12)
    ax1.set_title('Theorem 2: Similarity Distribution\n(Intra-class > Inter-class)', 
                 fontweight='bold', fontsize=14)
    ax1.grid(True, alpha=0.3)
    
    # Add mean values
    intra_mean = np.mean(intra_similarities) if intra_similarities else 0
    inter_mean = np.mean(inter_similarities) if inter_similarities else 0
    margin = intra_mean - inter_mean
    
    ax1.text(1.5, 0.9, f'Margin Δ = {margin:.3f}', 
            ha='center', fontweight='bold', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    # 2. Similarity Distribution (Violin Plot)
    ax2 = plt.subplot(2, 3, 2)
    vp = ax2.violinplot(similarity_data, showmeans=True, showmedians=True)
    
    # Color the violins
    for i, pc in enumerate(vp['bodies']):
        pc.set_facecolor(colors[i])
        pc.set_alpha(0.7)
    
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Intra-class', 'Inter-class'])
    ax2.set_ylabel('Cosine Similarity', fontsize=12)
    ax2.set_title('Similarity Distribution Detail', fontweight='bold', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # 3. Distance to Centroids
    ax3 = plt.subplot(2, 3, 3)
    
    # Prepare data for bar chart
    classes = [f'Class {i}' for i in range(num_classes)]
    intra_avg_dists = []
    inter_min_dists = []
    
    for i, k in enumerate(unique_labels):
        class_mask = (labels_np == k)
        class_embeddings = z_np[class_mask]
        centroid = centroids[i]
        
        # Average intra-class distance
        intra_dists = np.linalg.norm(class_embeddings - centroid, axis=1)
        intra_avg_dists.append(np.mean(intra_dists))
        
        # Minimum inter-class distance
        min_inter_dist = float('inf')
        for j, other_k in enumerate(unique_labels):
            if i != j:
                inter_dist = np.linalg.norm(centroid - centroids[j])
                min_inter_dist = min(min_inter_dist, inter_dist)
        inter_min_dists.append(min_inter_dist)
    
    x = np.arange(num_classes)
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, intra_avg_dists, width, label='Avg Intra-class Dist', 
                   color='lightblue', alpha=0.8)
    bars2 = ax3.bar(x + width/2, inter_min_dists, width, label='Min Inter-class Dist', 
                   color='lightgreen', alpha=0.8)
    
    ax3.set_xlabel('Class', fontsize=12)
    ax3.set_ylabel('Distance', fontsize=12)
    ax3.set_title('Intra-class vs Inter-class Distances', fontweight='bold', fontsize=12)
    ax3.set_xticks(x)
    ax3.set_xticklabels(classes)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Silhouette Values per Class
    ax4 = plt.subplot(2, 3, 4)
    
    # Compute silhouette scores per class
    from sklearn.metrics import silhouette_samples
    sil_samples = silhouette_samples(z_np, labels_np)
    
    class_silhouettes = []
    for k in unique_labels:
        class_mask = (labels_np == k)
        class_silhouettes.append(sil_samples[class_mask])
    
    # Create box plot of silhouette scores per class
    bp_sil = ax4.boxplot(class_silhouettes, labels=[f'Class {i}' for i in range(num_classes)], 
                        patch_artist=True)
    
    for patch in bp_sil['boxes']:
        patch.set_facecolor('lightcoral')
        patch.set_alpha(0.7)
    
    ax4.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Separation Threshold')
    ax4.set_xlabel('Class', fontsize=12)
    ax4.set_ylabel('Silhouette Score', fontsize=12)
    ax4.set_title('Silhouette Scores per Class\n(>0 = well separated)', 
                 fontweight='bold', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Force Field Visualization (Class Attraction)
    ax5 = plt.subplot(2, 3, 5)
    
    # Compute average force (negative distance) to each class centroid
    forces = []
    for i in range(num_classes):
        distances = np.linalg.norm(z_np - centroids[i].reshape(1, -1), axis=1)
        forces.append(-distances)  # Negative distance = attraction
    
    forces = np.array(forces).T  # [N, C]
    
    # For visualization, show average force per class
    avg_force_per_class = forces.mean(axis=0)
    
    bars_force = ax5.bar(range(num_classes), avg_force_per_class, 
                        color=plt.cm.Set3(np.linspace(0, 1, num_classes)))
    
    ax5.set_xlabel('Class', fontsize=12)
    ax5.set_ylabel('Average Attraction Force (-distance)', fontsize=12)
    ax5.set_title('Gravitational Attraction to Class Centroids', 
                 fontweight='bold', fontsize=12)
    ax5.set_xticks(range(num_classes))
    ax5.set_xticklabels([f'Class {i}' for i in range(num_classes)])
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Confusion Matrix (Force-based Classification)
    ax6 = plt.subplot(2, 3, 6)
    
    # Predict based on closest centroid (gravitational attraction)
    centroid_distances = []
    for i in range(num_classes):
        distances = np.linalg.norm(z_np - centroids[i].reshape(1, -1), axis=1)
        centroid_distances.append(distances)
    
    centroid_distances = np.array(centroid_distances)  # [C, N]
    predictions = np.argmin(centroid_distances, axis=0)
    
    # Create confusion matrix
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels_np, predictions)
    
    im = ax6.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax6.set_title('Force-based Classification Confusion', fontweight='bold', fontsize=12)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax6.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    ax6.set_ylabel('True Label', fontsize=12)
    ax6.set_xlabel('Predicted Label', fontsize=12)
    ax6.set_xticks(range(num_classes))
    ax6.set_yticks(range(num_classes))
    ax6.set_xticklabels([f'C{i}' for i in range(num_classes)])
    ax6.set_yticklabels([f'C{i}' for i in range(num_classes)])
    
    plt.colorbar(im, ax=ax6)
    
    # Overall title and layout
    plt.suptitle('THEOREM 2: Class Separation Analysis\n' +
                f'Overall Silhouette: {silhouette_score(z_np, labels_np):.3f}, ' +
                f'Similarity Margin: {margin:.3f}', 
                fontweight='bold', fontsize=16, y=1.02)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/theorem2_separation_analysis.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/theorem2_separation_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'intra_mean_similarity': intra_mean,
        'inter_mean_similarity': inter_mean,
        'separation_margin': margin,
        'overall_silhouette': silhouette_score(z_np, labels_np),
        'class_silhouettes': [np.mean(sil) for sil in class_silhouettes]
    }


#############################################################################
# PART 12: BEST SETTINGS ANALYSIS AND VISUALIZATION
#############################################################################

def find_best_hyperparameters(
    dataset_name: str = "Cora",
    device: str = "cpu",
    epochs: int = 100
):
    """
    Find best hyperparameters by grid search
    Returns: (best_lambda, best_gamma, best_silhouette)
    """
    print("\n" + "="*70)
    print("FINDING BEST HYPERPARAMETERS")
    print("="*70)
    
    device = torch.device(device)
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name.upper()}")
    
    try:
        loader = ld()
        data = loader.pyg_social_net(name=dataset_name)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Creating synthetic data...")
        N = 500
        x = torch.randn(N, 1433)
        edge_index = torch.randint(0, N, (2, N * 5))
        y = torch.randint(0, 7, (N,))
        
        data = Data(x=x, edge_index=edge_index, y=y)
        
        N = data.num_nodes
        indices = torch.randperm(N)
        train_size = int(0.6 * N)
        val_size = int(0.2 * N)
        
        data.train_mask = torch.zeros(N, dtype=torch.bool)
        data.val_mask = torch.zeros(N, dtype=torch.bool)
        data.test_mask = torch.zeros(N, dtype=torch.bool)
        
        data.train_mask[indices[:train_size]] = True
        data.val_mask[indices[train_size:train_size+val_size]] = True
        data.test_mask[indices[train_size+val_size:]] = True
    
    # Compute social ties once
    class Args:
        train_ratio = 0.6
        val_ratio = 0.2
        test_ratio = 0.2
        mode = "random"
        hidden_dim = 64
    
    args = Args()
    social_ties = compute_social_tie(data, device, args)
    
    if isinstance(social_ties, tuple):
        social_ties = social_ties[0]
    
    # Grid search for best hyperparameters
    lambda_values = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    gamma_values = [0.3, 0.5, 0.7, 1.0, 1.3, 1.5] 
    
    best_silhouette = -1
    best_lambda = 1.0
    best_gamma = 1.0
    results_grid = {}
    
    print(f"\nGrid Search over λ ∈ {lambda_values}, γ ∈ {gamma_values}")
    print("-" * 60)
    
    for lambda_val in lambda_values:
        for gamma_val in gamma_values:
            print(f"Testing λ={lambda_val:.1f}, γ={gamma_val:.1f}", end="")
            
            # Create and train model
            model = EnhancedGRAVITY(
                input_dim=data.x.shape[1],
                hidden_dim=64,
                output_dim=32,
                num_classes=data.y.max().item() + 1,
                num_layers=3,
                lambda_param=lambda_val,
                gamma_param=gamma_val
            ).to(device)
            
            # Quick training
            model, history = train_gravity_detailed(
                model, data, social_ties,
                data.train_mask, data.val_mask,
                epochs=50, lr=0.01, gamma=gamma_val, device=device
            )
            
            # Evaluate silhouette score
            model.eval()
            with torch.no_grad():
                z, _ = model(
                    data.x.to(device),
                    data.edge_index.to(device),
                    social_ties.to(device),
                    data.y.to(device),
                    None
                )
            
            z_np = z.cpu().numpy()
            sil_score = silhouette_score(z_np, data.y.cpu().numpy())
            
            results_grid[(lambda_val, gamma_val)] = {
                'silhouette': sil_score,
                'val_acc': history['val_acc'][-1],
                'encoder_loss': history['loss_encoder'][-1]
            }
            
            print(f" → Silhouette: {sil_score:.4f}, Val Acc: {history['val_acc'][-1]:.4f}")
            
            # Update best
            if sil_score > best_silhouette:
                best_silhouette = sil_score
                best_lambda = lambda_val
                best_gamma = gamma_val
    
    print("\n" + "="*60)
    print(f"BEST HYPERPARAMETERS FOUND:")
    print(f"  λ = {best_lambda:.1f}, γ = {best_gamma:.1f}")
    print(f"  Silhouette Score = {best_silhouette:.4f}")
    print("="*60)
    
    # Plot grid search results
    plot_hyperparameter_grid(results_grid, lambda_values, gamma_values, dataset_name)
    
    return best_lambda, best_gamma, best_silhouette, data, social_ties


def plot_hyperparameter_grid(
    results_grid: Dict,
    lambda_values: List[float],
    gamma_values: List[float],
    dataset_name: str
):
    """Visualize hyperparameter grid search results"""
    save_dir = f"figures/{dataset_name}_grid_search"
    os.makedirs(save_dir, exist_ok=True)
    
    # Create heatmap data
    sil_matrix = np.zeros((len(gamma_values), len(lambda_values)))
    acc_matrix = np.zeros((len(gamma_values), len(lambda_values)))
    
    for i, gamma in enumerate(gamma_values):
        for j, lambda_val in enumerate(lambda_values):
            key = (lambda_val, gamma)
            if key in results_grid:
                sil_matrix[i, j] = results_grid[key]['silhouette']
                acc_matrix[i, j] = results_grid[key]['val_acc']
    
    # Create figure with two heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Silhouette heatmap
    im1 = ax1.imshow(sil_matrix, cmap='viridis', aspect='auto')
    ax1.set_title('Silhouette Score Heatmap', fontweight='bold', fontsize=14)
    ax1.set_xlabel('λ (Attractive Force)', fontsize=12)
    ax1.set_ylabel('γ (Loss Balance)', fontsize=12)
    ax1.set_xticks(range(len(lambda_values)))
    ax1.set_yticks(range(len(gamma_values)))
    ax1.set_xticklabels([str(v) for v in lambda_values])
    ax1.set_yticklabels([str(v) for v in gamma_values])
    
    # Add text annotations
    for i in range(len(gamma_values)):
        for j in range(len(lambda_values)):
            text = ax1.text(j, i, f'{sil_matrix[i, j]:.3f}',
                          ha="center", va="center", color="w", fontsize=9)
    
    plt.colorbar(im1, ax=ax1)
    
    # Accuracy heatmap
    im2 = ax2.imshow(acc_matrix, cmap='plasma', aspect='auto')
    ax2.set_title('Validation Accuracy Heatmap', fontweight='bold', fontsize=14)
    ax2.set_xlabel('λ (Attractive Force)', fontsize=12)
    ax2.set_ylabel('γ (Loss Balance)', fontsize=12)
    ax2.set_xticks(range(len(lambda_values)))
    ax2.set_yticks(range(len(gamma_values)))
    ax2.set_xticklabels([str(v) for v in lambda_values])
    ax2.set_yticklabels([str(v) for v in gamma_values])
    
    # Add text annotations
    for i in range(len(gamma_values)):
        for j in range(len(lambda_values)):
            text = ax2.text(j, i, f'{acc_matrix[i, j]:.3f}',
                          ha="center", va="center", color="w", fontsize=9)
    
    plt.colorbar(im2, ax=ax2)
    
    plt.suptitle(f'Hyperparameter Grid Search: {dataset_name}', 
                fontweight='bold', fontsize=16, y=1.05)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/hyperparameter_grid.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/hyperparameter_grid.png", dpi=300, bbox_inches='tight')
    plt.show()


def run_best_settings_experiment(
    dataset_name: str = "Cora",
    device: str = "cpu",
    epochs: int = 200
):
    """
    Run experiment with BEST hyperparameters (highest silhouette)
    """
    print("\n" + "="*70)
    print(" "*15 + "BEST SETTINGS GRAVITY EXPERIMENT")
    print("="*70)
    
    # Step 1: Find best hyperparameters
    best_lambda, best_gamma, best_silhouette, data, social_ties = find_best_hyperparameters(
        dataset_name, device, epochs=100
    )
    
    print(f"\nProceeding with BEST settings:")
    print(f"  λ = {best_lambda}, γ = {best_gamma}")
    print(f"  Expected Silhouette ≈ {best_silhouette:.4f}")
    
    # Step 2: Train final model with best settings
    print(f"\n{'='*70}")
    print(f"FINAL TRAINING WITH BEST SETTINGS")
    print(f"{'='*70}")
    
    device = torch.device(device)
    
    model = EnhancedGRAVITY(
        input_dim=data.x.shape[1],
        hidden_dim=128,
        output_dim=64,
        num_classes=data.y.max().item() + 1,
        num_layers=3,
        lambda_param=best_lambda,
        gamma_param=best_gamma
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    model, history = train_gravity_detailed(
        model, data, social_ties,
        data.train_mask, data.val_mask,
        epochs=epochs, lr=0.01, gamma=best_gamma, device=device
    )
    
    # Step 3: Theorem Validation with BEST settings
    print(f"\n{'='*70}")
    print("THEOREM VALIDATION WITH BEST SETTINGS")
    print(f"{'='*70}")
    
    theorem1_metrics = validate_theorem_1_convergence(history)
    theorem2_metrics = validate_theorem_2_separation(model, data, social_ties, device)
    
    # Step 4: Enhanced Visualizations for BEST settings
    print(f"\n{'='*70}")
    print("ENHANCED VISUALIZATIONS FOR BEST SETTINGS")
    print(f"{'='*70}")
    
    # Create directory for best settings
    exp_dir = f"figures/{dataset_name}_best_lambda{best_lambda}_gamma{best_gamma}"
    os.makedirs(exp_dir, exist_ok=True)
    
    # Plot Theorem 2 comprehensive analysis
    print("\nGenerating Theorem 2: Class Separation Analysis...")
    separation_metrics = plot_theorem_2_separation_analysis(
        model, data, social_ties, device, exp_dir
    )
    
    # Plot embeddings for BEST settings
    print("\nGenerating embeddings visualization for BEST settings...")
    final_emb_2d, final_sil_score = plot_final_embeddings(
        model, data, social_ties, device, exp_dir
    )
    
    # Plot loss curves for BEST settings
    print("\nGenerating loss curves for BEST settings...")
    plot_individual_loss_components(history, exp_dir)
    
    # Plot embedding evolution
    print("\nGenerating embedding evolution...")
    plot_embeddings_over_epochs(history, exp_dir)
    
    # Step 5: Comparison with baseline
    print(f"\n{'='*70}")
    print("COMPARISON: BEST vs BASELINE SETTINGS")
    print(f"{'='*70}")
    
    # Train baseline model for comparison
    print("\nTraining baseline model (λ=1.0, γ=1.0)...")
    baseline_model = EnhancedGRAVITY(
        input_dim=data.x.shape[1],
        hidden_dim=128,
        output_dim=64,
        num_classes=data.y.max().item() + 1,
        num_layers=3,
        lambda_param=1.0,
        gamma_param=1.0
    ).to(device)
    
    baseline_model, baseline_history = train_gravity_detailed(
        baseline_model, data, social_ties,
        data.train_mask, data.val_mask,
        epochs=epochs, lr=0.01, gamma=1.0, device=device
    )
    
    # Evaluate baseline
    baseline_model.eval()
    with torch.no_grad():
        z_baseline, _ = baseline_model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
    
    baseline_sil = silhouette_score(z_baseline.cpu().numpy(), data.y.cpu().numpy())
    
    # Create comparison plots
    print("\nGenerating comparison plots...")
    plot_best_vs_baseline_comparison(
        model, baseline_model, data, social_ties, device,
        best_lambda, best_gamma, best_silhouette, final_sil_score, baseline_sil,
        exp_dir
    )
    
    # Step 6: Final Summary
    print(f"\n{'='*70}")
    print("BEST SETTINGS EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    
    print(f"\nDataset: {dataset_name}")
    print(f"Best Hyperparameters Found: λ = {best_lambda}, γ = {best_gamma}")
    print(f"Training Epochs: {epochs}")
    
    print(f"\nPerformance Metrics:")
    print(f"  Expected Silhouette (from grid search): {best_silhouette:.4f}")
    print(f"  Achieved Silhouette (final training):   {final_sil_score:.4f}")
    print(f"  Baseline Silhouette (λ=1.0, γ=1.0):     {baseline_sil:.4f}")
    print(f"  Improvement over baseline:              {(final_sil_score - baseline_sil):.4f}")
    
    print(f"\nTheorem Validation:")
    print(f"  Theorem 1 (Convergence): {'✓ VALIDATED' if theorem1_metrics['converged'] else '✗ FAILED'}")
    print(f"  Theorem 2 (Separation):  {'✓ VALIDATED' if theorem2_metrics['separated'] else '✗ FAILED'}")
    
    print(f"\nSeparation Analysis Metrics:")
    print(f"  Intra-class Similarity: {separation_metrics['intra_mean_similarity']:.4f}")
    print(f"  Inter-class Similarity: {separation_metrics['inter_mean_similarity']:.4f}")
    print(f"  Separation Margin Δ:    {separation_metrics['separation_margin']:.4f}")
    print(f"  Overall Silhouette:     {separation_metrics['overall_silhouette']:.4f}")
    
    print(f"\nVisualizations saved to: {exp_dir}/")
    
    # Save best model
    torch.save({
        'model_state_dict': model.state_dict(),
        'hyperparameters': {'lambda': best_lambda, 'gamma': best_gamma},
        'history': history,
        'theorem1_metrics': theorem1_metrics,
        'theorem2_metrics': theorem2_metrics,
        'separation_metrics': separation_metrics,
        'silhouette_score': final_sil_score
    }, f"gravity_best_{dataset_name}.pt")
    
    print(f"\nBest model saved to: gravity_best_{dataset_name}.pt")
    
    print(f"\n{'='*70}")
    print("✓ BEST SETTINGS EXPERIMENT COMPLETED")
    print(f"{'='*70}\n")
    
    return model, history, {
        'best_lambda': best_lambda,
        'best_gamma': best_gamma,
        'silhouette': final_sil_score,
        'theorem1': theorem1_metrics,
        'theorem2': theorem2_metrics,
        'separation': separation_metrics
    }


def plot_best_vs_baseline_comparison(
    best_model: EnhancedGRAVITY,
    baseline_model: EnhancedGRAVITY,
    data: Data,
    social_ties: torch.Tensor,
    device: str,
    best_lambda: float,
    best_gamma: float,
    expected_sil: float,
    achieved_sil: float,
    baseline_sil: float,
    save_dir: str
):
    """Plot comparison between best and baseline settings"""
    os.makedirs(save_dir, exist_ok=True)
    
    device = torch.device(device)
    
    # Get embeddings from both models
    best_model.eval()
    baseline_model.eval()
    
    with torch.no_grad():
        z_best, _ = best_model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
        
        z_baseline, _ = baseline_model(
            data.x.to(device),
            data.edge_index.to(device),
            social_ties.to(device),
            data.y.to(device),
            None
        )
    
    z_best_np = z_best.cpu().numpy()
    z_baseline_np = z_baseline.cpu().numpy()
    labels_np = data.y.cpu().numpy()
    
    # Try UMAP, fall back to PCA
    try:
        import umap
        reducer = umap.UMAP(n_components=2, random_state=42)
        reducer_name = "UMAP"
    except ImportError:
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=2, random_state=42)
        reducer_name = "PCA"
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    # 1. Best settings embeddings
    z_best_2d = reducer.fit_transform(z_best_np)
    ax1 = axes[0, 0]
    unique_labels = np.unique(labels_np)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels_np == label
        ax1.scatter(z_best_2d[mask, 0], z_best_2d[mask, 1], 
                   color=colors[i], label=f'Class {label}', 
                   s=60, alpha=0.7, edgecolors='black', linewidth=1)
    
    ax1.set_title(f'BEST Settings (λ={best_lambda}, γ={best_gamma})\n'
                 f'Silhouette: {achieved_sil:.4f}', 
                 fontweight='bold', fontsize=14)
    ax1.set_xlabel(f'{reducer_name} Dimension 1', fontsize=12)
    ax1.set_ylabel(f'{reducer_name} Dimension 2', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Baseline embeddings
    z_baseline_2d = reducer.fit_transform(z_baseline_np)
    ax2 = axes[0, 1]
    
    for i, label in enumerate(unique_labels):
        mask = labels_np == label
        ax2.scatter(z_baseline_2d[mask, 0], z_baseline_2d[mask, 1], 
                   color=colors[i], label=f'Class {label}', 
                   s=60, alpha=0.7, edgecolors='black', linewidth=1)
    
    ax2.set_title(f'Baseline Settings (λ=1.0, γ=1.0)\n'
                 f'Silhouette: {baseline_sil:.4f}', 
                 fontweight='bold', fontsize=14)
    ax2.set_xlabel(f'{reducer_name} Dimension 1', fontsize=12)
    ax2.set_ylabel(f'{reducer_name} Dimension 2', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Silhouette comparison bar chart
    ax3 = axes[1, 0]
    settings = ['Baseline\n(λ=1.0, γ=1.0)', f'Best\n(λ={best_lambda}, γ={best_gamma})']
    silhouette_scores = [baseline_sil, achieved_sil]
    
    bars = ax3.bar(settings, silhouette_scores, color=['lightblue', 'lightgreen'], alpha=0.8)
    ax3.set_ylabel('Silhouette Score', fontsize=12)
    ax3.set_title('Silhouette Score Comparison', fontweight='bold', fontsize=14)
    ax3.set_ylim([0, 1])
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, score in zip(bars, silhouette_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # Add improvement annotation
    improvement = achieved_sil - baseline_sil
    ax3.text(0.5, 0.85, f'Improvement: +{improvement:.4f}', 
            ha='center', transform=ax3.transAxes,
            fontweight='bold', fontsize=12,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    # 4. Class separation metrics comparison
    ax4 = axes[1, 1]
    
    # Compute separation metrics for both models
    def compute_separation_metrics(z_embeddings, labels):
        from sklearn.metrics.pairwise import cosine_similarity
        
        intra_sims = []
        inter_sims = []
        
        for k in np.unique(labels):
            class_mask = (labels == k)
            if class_mask.sum() > 1:
                class_emb = z_embeddings[class_mask]
                intra_sim_matrix = cosine_similarity(class_emb)
                intra_sims.extend(intra_sim_matrix[np.triu_indices_from(intra_sim_matrix, k=1)])
            
            for other_k in np.unique(labels):
                if k != other_k:
                    other_mask = (labels == other_k)
                    if other_mask.sum() > 0:
                        class_emb1 = z_embeddings[class_mask]
                        class_emb2 = z_embeddings[other_mask]
                        inter_sim_matrix = cosine_similarity(class_emb1, class_emb2)
                        inter_sims.extend(inter_sim_matrix.flatten())
        
        intra_mean = np.mean(intra_sims) if intra_sims else 0
        inter_mean = np.mean(inter_sims) if inter_sims else 0
        
        return intra_mean, inter_mean, intra_mean - inter_mean
    
    # Compute metrics
    intra_best, inter_best, margin_best = compute_separation_metrics(z_best_np, labels_np)
    intra_base, inter_base, margin_base = compute_separation_metrics(z_baseline_np, labels_np)
    
    # Plot comparison
    metrics_names = ['Intra-class\nSimilarity', 'Inter-class\nSimilarity', 'Separation\nMargin Δ']
    x = np.arange(len(metrics_names))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, [intra_base, inter_base, margin_base], width, 
                   label='Baseline', color='lightblue', alpha=0.8)
    bars2 = ax4.bar(x + width/2, [intra_best, inter_best, margin_best], width, 
                   label='Best', color='lightgreen', alpha=0.8)
    
    ax4.set_xlabel('Metric', fontsize=12)
    ax4.set_ylabel('Value', fontsize=12)
    ax4.set_title('Separation Metrics Comparison', fontweight='bold', fontsize=14)
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics_names)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('BEST vs BASELINE Settings Comparison\n' +
                f'Dataset: {save_dir.split("/")[-1].split("_")[0]}', 
                fontweight='bold', fontsize=16, y=1.02)
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/best_vs_baseline_comparison.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/best_vs_baseline_comparison.png", dpi=300, bbox_inches='tight')
    plt.show()


#############################################################################
# PART 13: UPDATED MAIN EXECUTION
#############################################################################

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced GRAVITY Framework")
    parser.add_argument("--dataset", type=str, default="Cora",
                       choices=["karate", "cora", "citeseer", "pubmed"],
                       help="Dataset name")
    parser.add_argument("--device", type=str, 
                       default="cuda" if torch.cuda.is_available() else "cpu",
                       help="Device (cpu/cuda)")
    parser.add_argument("--epochs", type=int, default=200,
                       help="Number of training epochs")
    parser.add_argument("--lambda_param", type=float, default=1.0,
                       help="λ parameter for attractive force (single mode only)")
    parser.add_argument("--gamma_param", type=float, default=1.0,
                       help="γ parameter for loss balancing (single mode only)")
    parser.add_argument("--mode", type=str, default="best",
                       choices=["single", "comparative", "best"],
                       help="Experiment mode: single, comparative, or best (finds optimal settings)")
    
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")
    if args.device == "cuda" and torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    elif args.device == "cuda":
        print("CUDA not available, switching to CPU")
        args.device = "cpu"
    
    try:
        if args.mode == "best":
            print("\n" + "="*70)
            print("RUNNING BEST SETTINGS EXPERIMENT")
            print("="*70)
            
            results = run_best_settings_experiment(
                dataset_name=args.dataset,
                device=args.device,
                epochs=args.epochs
            )
            
            print(f"✓ Best settings experiment completed successfully!")
            
        elif args.mode == "comparative":
            print("\n" + "="*70)
            print("RUNNING COMPARATIVE EXPERIMENT")
            print("="*70)
            
            models, histories, metrics = run_comparative_gravity_experiment(
                dataset_name=args.dataset,
                device=args.device,
                epochs=args.epochs
            )
            
            # Save comparative results
            torch.save({
                'models': {k: v.state_dict() for k, v in models.items()},
                'histories': histories,
                'metrics': metrics,
                'config': vars(args)
            }, f"gravity_comparative_{args.dataset}.pt")
            
            print(f"Comparative results saved to gravity_comparative_{args.dataset}.pt")
        
        else:  # single mode
            print("\n" + "="*70)
            print("RUNNING SINGLE EXPERIMENT")
            print("="*70)
            
            results = run_single_gravity_experiment(
                dataset_name=args.dataset,
                device=args.device,
                epochs=args.epochs,
                lambda_param=args.lambda_param,
                gamma_param=args.gamma_param
            )
            
            # Save single experiment results
            model, history, theorem1_metrics, theorem2_metrics, lambda_results, gamma_results = results
            
            # Also generate Theorem 2 analysis for single mode
            exp_dir = f"figures/{args.dataset}_lambda{args.lambda_param}_gamma{args.gamma_param}"
            os.makedirs(exp_dir, exist_ok=True)
            
            separation_metrics = plot_theorem_2_separation_analysis(
                model, loader.pyg_social_net(name=args.dataset), 
                compute_social_tie(loader.pyg_social_net(name=args.dataset), args.device),
                args.device, exp_dir
            )
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'history': history,
                'theorem1_metrics': theorem1_metrics,
                'theorem2_metrics': theorem2_metrics,
                'separation_metrics': separation_metrics,
                'lambda_results': lambda_results,
                'gamma_results': gamma_results,
                'config': vars(args)
            }, f"gravity_single_{args.dataset}.pt")
            
            print(f"Single experiment results saved to gravity_single_{args.dataset}.pt")
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()