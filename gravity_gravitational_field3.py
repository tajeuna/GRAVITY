#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRAVITY: Self-Contained Best Settings Implementation
=====================================================

This is a STANDALONE version that includes all necessary code.
No external imports from gravity_enhanced needed.

Usage:
    python gravity_standalone_best.py --dataset Cora --mode quick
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
from torch_geometric.utils import to_dense_adj

# Import only from user's existing modules
from datahandler import SamplingSuite as ss
from datahandler import load_data as ld
from gravity_log_space_social_tie_4 import (
    DataSplit,
    SocialTieComputer as STC,
    run_social_tie_experiment,
    get_device,
    set_seed
)

warnings.filterwarnings('ignore')
torch.manual_seed(42)
np.random.seed(42)


#############################################################################
# PART 1: SOCIAL TIE COMPUTATION
#############################################################################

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
# PART 2: MODEL ARCHITECTURE
#############################################################################

class GravitationalEncoder(nn.Module):
    """Enhanced Encoder with λ parameter"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, 
                 num_layers: int = 3, lambda_param: float = 1.0):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.lambda_param = lambda_param
        
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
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
        
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.Tanh()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                social_ties: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            original_indices = mask.nonzero(as_tuple=True)[0]
            x = x[mask]
            social_ties = social_ties[mask][:, mask]
        else:
            original_indices = None
        
        N = x.shape[0]
        h = self.input_proj(x)
        
        for layer in self.layers:
            social_ties_normalized = social_ties.clone()
            social_ties_normalized.fill_diagonal_(0)
            row_sums = social_ties_normalized.sum(dim=1, keepdim=True)
            social_ties_normalized = social_ties_normalized / (row_sums + 1e-8)
            social_ties_weighted = self.lambda_param * social_ties_normalized
            
            messages = torch.mm(social_ties_weighted, h)
            h = h + layer(messages)
            h = F.relu(h)
        
        z = self.output_proj(h)
        
        if mask is not None and original_indices is not None:
            full_z = torch.zeros(mask.shape[0], self.output_dim, 
                                device=z.device, dtype=z.dtype)
            full_z[original_indices] = z
            return full_z
        
        return z


class EnhancedGRAVITY(nn.Module):
    """Enhanced GRAVITY model"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_classes: int, num_layers: int = 3,
                 lambda_param: float = 1.0, gamma_param: float = 1.0):
        super().__init__()
        
        self.encoder = GravitationalEncoder(
            input_dim, hidden_dim, output_dim, num_layers, lambda_param
        )
        
        self.discriminator = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.num_classes = num_classes
        self.output_dim = output_dim
        self.gamma_param = gamma_param
    
    def compute_force_signatures(self, z: torch.Tensor, labels: torch.Tensor,
                                 mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is not None:
            masked_indices = mask.nonzero(as_tuple=True)[0]
            z_masked = z[masked_indices] if z.shape[0] == mask.shape[0] else z
            labels_masked = labels[masked_indices] if labels.shape[0] == mask.shape[0] else labels
        else:
            z_masked = z
            labels_masked = labels
        
        class_centers = []
        for k in range(self.num_classes):
            class_mask = (labels_masked == k)
            if class_mask.sum() > 0:
                center = z_masked[class_mask].mean(dim=0)
            else:
                center = torch.zeros(self.output_dim, device=z.device)
            class_centers.append(center)
        
        class_centers = torch.stack(class_centers)
        distances = torch.cdist(z_masked, class_centers, p=2)
        force_signatures = -distances
        
        if mask is not None and z.shape[0] == mask.shape[0]:
            full_force = torch.zeros(mask.shape[0], self.num_classes, 
                                   device=z.device, dtype=z.dtype)
            full_force[masked_indices] = force_signatures
            return full_force
        
        return force_signatures
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                social_ties: torch.Tensor, labels: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x, edge_index, social_ties, mask)
        force_sigs = self.compute_force_signatures(z, labels, mask)
        
        if mask is not None:
            masked_indices = mask.nonzero(as_tuple=True)[0]
            if force_sigs.shape[0] == mask.shape[0]:
                force_sigs_masked = force_sigs[masked_indices]
            else:
                force_sigs_masked = force_sigs
            
            logits_masked = self.discriminator(force_sigs_masked)
            full_logits = torch.zeros(mask.shape[0], self.num_classes, 
                                    device=x.device, dtype=x.dtype)
            full_logits[masked_indices] = logits_masked
            logits = full_logits
        else:
            logits = self.discriminator(force_sigs)
        
        return z, logits


#############################################################################
# PART 3: LOSS FUNCTIONS
#############################################################################

def encoder_silhouette_loss(z: torch.Tensor, labels: torch.Tensor, 
                            mask: torch.Tensor) -> Tuple[torch.Tensor, float]:
    if mask.sum() < 2:
        return torch.tensor(0.0, device=z.device), 0.5
    
    z_masked = z[mask]
    labels_masked = labels[mask]
    N = z_masked.shape[0]
    
    dist_matrix = torch.cdist(z_masked, z_masked, p=2)
    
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
    
    if max(avg_intra, avg_inter) > 0:
        silhouette = (avg_inter - avg_intra) / (max(avg_intra, avg_inter) + 1e-8)
        silhouette_normalized = (silhouette + 1) / 2
    else:
        silhouette_normalized = torch.tensor(0.5, device=z.device)
    
    loss = 1 - silhouette_normalized
    
    return loss, silhouette_normalized.item()


def discriminator_ce_loss(logits: torch.Tensor, labels: torch.Tensor, 
                         mask: torch.Tensor) -> torch.Tensor:
    logits_masked = logits[mask]
    labels_masked = labels[mask]
    return F.cross_entropy(logits_masked, labels_masked)


def combined_gravity_loss(z: torch.Tensor, logits: torch.Tensor,
                          labels: torch.Tensor, mask: torch.Tensor,
                          gamma: float = 1.0) -> Tuple[torch.Tensor, Dict]:
    loss_encoder, silhouette_score = encoder_silhouette_loss(z, labels, mask)
    loss_discriminator = discriminator_ce_loss(logits, labels, mask)
    total_loss = loss_encoder + gamma * loss_discriminator
    
    metrics = {
        'loss_encoder': loss_encoder.item(),
        'loss_discriminator': loss_discriminator.item(),
        'total_loss': total_loss.item(),
        'silhouette_score': silhouette_score
    }
    
    return total_loss, metrics


#############################################################################
# PART 4: TRAINING
#############################################################################

def train_gravity_detailed(model: EnhancedGRAVITY, data: Data,
                          social_ties: torch.Tensor, train_mask: torch.Tensor,
                          val_mask: torch.Tensor, epochs: int = 100,
                          lr: float = 0.01, gamma: float = 1.0,
                          device: str = "cpu"):
    device = torch.device(device)
    
    model = model.to(device)
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    social_ties = social_ties.to(device)
    train_mask = train_mask.to(device)
    val_mask = val_mask.to(device)
    
    if train_mask.dtype != torch.bool:
        train_mask = train_mask.bool()
    if val_mask.dtype != torch.bool:
        val_mask = val_mask.bool()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )
    
    history = {
        'epoch': [],
        'loss_encoder': [],
        'loss_discriminator': [],
        'total_loss': [],
        'silhouette_score': [],
        'train_acc': [],
        'val_acc': [],
        'embeddings': []
    }
    
    best_val_acc = 0.0
    best_state = None
    
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        
        z, logits = model(x, edge_index, social_ties, y, train_mask)
        loss, metrics = combined_gravity_loss(z, logits, y, train_mask, gamma)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        model.eval()
        with torch.no_grad():
            z_eval, logits_eval = model(x, edge_index, social_ties, y, None)
            train_acc = (logits_eval[train_mask].argmax(1) == y[train_mask]).float().mean()
            val_acc = (logits_eval[val_mask].argmax(1) == y[val_mask]).float().mean()
        
        scheduler.step(loss)
        
        history['epoch'].append(epoch)
        history['loss_encoder'].append(metrics['loss_encoder'])
        history['loss_discriminator'].append(metrics['loss_discriminator'])
        history['total_loss'].append(metrics['total_loss'])
        history['silhouette_score'].append(metrics['silhouette_score'])
        history['train_acc'].append(train_acc.item())
        history['val_acc'].append(val_acc.item())
        
        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            history['embeddings'].append({
                'epoch': epoch,
                'z': z_eval.cpu().detach().numpy(),
                'labels': y.cpu().numpy()
            })
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()
        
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
    
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✓ Best validation accuracy: {best_val_acc:.4f}")
    
    return model, history


#############################################################################
# PART 5: HYPERPARAMETER SEARCH
#############################################################################

def find_best_settings(data: Data, social_ties: torch.Tensor,
                      train_mask: torch.Tensor, val_mask: torch.Tensor,
                      device: str = "cpu", mode: str = "quick") -> Dict:
    """Find best hyperparameters"""
    
    print(f"\n{'='*70}")
    print(f"HYPERPARAMETER SEARCH ({mode.upper()} MODE)")
    print(f"{'='*70}\n")
    
    device = torch.device(device)
    num_classes = data.y.max().item() + 1
    
    # Theoretically justified ranges based on paper analysis
    # λ ∈ [0,1]: threshold for s_{i,j} × t_{i,j} where both are in [0,1]
    # γ around 1: balances encoder (∈[0,1]) and discriminator (cross-entropy)
    
    if mode == "quick":
        lambda_values = [0.3, 0.5, 0.7, 1.0]      # ≤ 1.0 (threshold)
        gamma_values = [0.5, 0.7, 1.0, 1.3]       # Around 1.0 (balance)
        hidden_dims = [128]
        output_dims = [64]
    else:  # comprehensive
        lambda_values = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]  # Full [0,1] range
        gamma_values = [0.3, 0.5, 0.7, 1.0, 1.3, 1.5]        # Centered at 1.0
        hidden_dims = [64, 128, 256]
        output_dims = [32, 64]
    
    results = []
    best_result = None
    best_silhouette = -1
    
    total = len(lambda_values) * len(gamma_values) * len(hidden_dims) * len(output_dims)
    print(f"Testing {total} combinations...\n")
    
    pbar = tqdm(total=total, desc="Search Progress")
    
    for hidden_dim in hidden_dims:
        for output_dim in output_dims:
            for lambda_val in lambda_values:
                for gamma_val in gamma_values:
                    pbar.set_description(
                        f"λ={lambda_val:.1f}, γ={gamma_val:.1f}, h={hidden_dim}, o={output_dim}"
                    )
                    
                    model = EnhancedGRAVITY(
                        input_dim=data.x.shape[1],
                        hidden_dim=hidden_dim,
                        output_dim=output_dim,
                        num_classes=num_classes,
                        num_layers=3,
                        lambda_param=lambda_val,
                        gamma_param=gamma_val
                    )
                    
                    model, history = train_gravity_detailed(
                        model, data, social_ties,
                        train_mask, val_mask,
                        epochs=50, lr=0.01, gamma=gamma_val, device=device
                    )
                    
                    model.eval()
                    with torch.no_grad():
                        z, logits = model(
                            data.x.to(device),
                            data.edge_index.to(device),
                            social_ties.to(device),
                            data.y.to(device),
                            None
                        )
                        
                        val_acc = (
                            logits[val_mask.to(device)].argmax(1) == 
                            data.y[val_mask].to(device)
                        ).float().mean().item()
                        
                        z_np = z.cpu().numpy()
                        y_np = data.y.cpu().numpy()
                        
                        try:
                            sil_score = silhouette_score(z_np, y_np)
                        except:
                            sil_score = 0.0
                    
                    result = {
                        'lambda': lambda_val,
                        'gamma': gamma_val,
                        'hidden_dim': hidden_dim,
                        'output_dim': output_dim,
                        'val_acc': val_acc,
                        'silhouette': sil_score,
                        'model_state': model.state_dict()
                    }
                    
                    results.append(result)
                    
                    if sil_score > best_silhouette:
                        best_silhouette = sil_score
                        best_result = result
                        pbar.set_postfix({
                            'Best Sil': f'{sil_score:.4f}',
                            'Val Acc': f'{val_acc:.4f}'
                        })
                    
                    pbar.update(1)
    
    pbar.close()
    
    print(f"\n{'='*70}")
    print("SEARCH RESULTS")
    print(f"{'='*70}")
    print(f"\nBest Silhouette Score: {best_silhouette:.4f}")
    print(f"Best Validation Accuracy: {best_result['val_acc']:.4f}")
    print(f"\nBest Hyperparameters:")
    print(f"  λ (lambda): {best_result['lambda']}")
    print(f"  γ (gamma): {best_result['gamma']}")
    print(f"  Hidden Dim: {best_result['hidden_dim']}")
    print(f"  Output Dim: {best_result['output_dim']}")
    
    return {
        'best': best_result,
        'all_results': sorted(results, key=lambda x: x['silhouette'], reverse=True)
    }


#############################################################################
# PART 6: VISUALIZATION - THEOREM 2
#############################################################################

def plot_theorem_2_detailed(model: EnhancedGRAVITY, data: Data,
                            social_ties: torch.Tensor, device: str = "cpu",
                            save_dir: str = "figures"):
    """Detailed Theorem 2 visualization"""
    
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
    unique_labels = np.unique(labels_np)
    n_classes = len(unique_labels)
    
    # Compute metrics
    intra_class_sims = {}
    inter_class_sims = {}
    
    for label in unique_labels:
        mask = (labels_np == label)
        class_emb = z_np[mask]
        
        if len(class_emb) > 1:
            sim_matrix = cosine_similarity(class_emb)
            triu_indices = np.triu_indices_from(sim_matrix, k=1)
            intra_sims = sim_matrix[triu_indices]
            intra_class_sims[label] = intra_sims
        else:
            intra_class_sims[label] = np.array([1.0])
    
    for i, label1 in enumerate(unique_labels):
        for label2 in unique_labels[i+1:]:
            mask1 = (labels_np == label1)
            mask2 = (labels_np == label2)
            
            emb1 = z_np[mask1]
            emb2 = z_np[mask2]
            
            sim_matrix = cosine_similarity(emb1, emb2)
            inter_sims = sim_matrix.flatten()
            inter_class_sims[(label1, label2)] = inter_sims
    
    # Create plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Distribution comparison
    ax = axes[0, 0]
    all_intra = np.concatenate([sims for sims in intra_class_sims.values()])
    all_inter = np.concatenate([sims for sims in inter_class_sims.values()])
    
    ax.hist(all_intra, bins=50, alpha=0.7, label='Intra-class', color='green', density=True)
    ax.hist(all_inter, bins=50, alpha=0.7, label='Inter-class', color='red', density=True)
    ax.axvline(all_intra.mean(), color='darkgreen', linestyle='--', 
               label=f'Intra Mean: {all_intra.mean():.3f}', linewidth=2)
    ax.axvline(all_inter.mean(), color='darkred', linestyle='--', 
               label=f'Inter Mean: {all_inter.mean():.3f}', linewidth=2)
    ax.set_xlabel('Cosine Similarity', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Theorem 2: Intra vs Inter-class Similarity', fontweight='bold', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 2. Box plot
    ax = axes[0, 1]
    bp = ax.boxplot([all_intra, all_inter], labels=['Intra-class', 'Inter-class'], 
                     patch_artist=True)
    bp['boxes'][0].set_facecolor('lightgreen')
    bp['boxes'][1].set_facecolor('lightcoral')
    ax.set_ylabel('Cosine Similarity', fontsize=12)
    ax.set_title('Similarity Comparison', fontweight='bold', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    margin = all_intra.mean() - all_inter.mean()
    ax.text(1.5, 0.5, f'Separation\nMargin Δ:\n{margin:.4f}', 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
            fontsize=11, ha='center')
    
    # 3. Class cohesion
    ax = axes[1, 0]
    class_means = [intra_class_sims[label].mean() for label in unique_labels]
    class_stds = [intra_class_sims[label].std() for label in unique_labels]
    
    x_pos = np.arange(len(unique_labels))
    ax.bar(x_pos, class_means, yerr=class_stds, alpha=0.7, 
           color='steelblue', capsize=5)
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Mean Intra-class Similarity', fontsize=12)
    ax.set_title('Per-Class Cohesion', fontweight='bold', fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'C{int(l)}' for l in unique_labels])
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Similarity heatmap
    ax = axes[1, 1]
    inter_matrix = np.zeros((n_classes, n_classes))
    for (l1, l2), sims in inter_class_sims.items():
        i1 = np.where(unique_labels == l1)[0][0]
        i2 = np.where(unique_labels == l2)[0][0]
        mean_sim = sims.mean()
        inter_matrix[i1, i2] = mean_sim
        inter_matrix[i2, i1] = mean_sim
    
    im = ax.imshow(inter_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Class', fontsize=12)
    ax.set_title('Inter-class Similarity Matrix', fontweight='bold', fontsize=14)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels([f'C{int(l)}' for l in unique_labels])
    ax.set_yticklabels([f'C{int(l)}' for l in unique_labels])
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Similarity', fontsize=10)
    
    plt.suptitle('Theorem 2: Detailed Class Separation Analysis', 
                 fontweight='bold', fontsize=16, y=0.995)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/theorem_2_detailed.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/theorem_2_detailed.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return {
        'intra_mean': all_intra.mean(),
        'inter_mean': all_inter.mean(),
        'separation_margin': margin,
        'intra_std': all_intra.std(),
        'inter_std': all_inter.std()
    }


#############################################################################
# PART 7: VISUALIZATION - EMBEDDINGS
#############################################################################

def plot_final_embeddings(model: EnhancedGRAVITY, data: Data,
                         social_ties: torch.Tensor, device: str = "cpu",
                         save_dir: str = "figures"):
    """Plot final embeddings"""
    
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
                           n_neighbors=min(15, len(z_np)-1))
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
    plt.title(f'GRAVITY: Final Embeddings (BEST Settings)', fontweight='bold', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    
    sil_score = silhouette_score(z_np, labels_np)
    
    plt.figtext(0.02, 0.98, f'Silhouette: {sil_score:.3f}', 
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f"{save_dir}/final_embeddings_BEST.pdf", dpi=300, bbox_inches='tight')
    plt.savefig(f"{save_dir}/final_embeddings_BEST.png", dpi=300, bbox_inches='tight')
    plt.show()
    
    return z_2d, sil_score


#############################################################################
# PART 8: MAIN FUNCTION
#############################################################################

def run_complete_experiment(dataset_name: str = "Cora", device: str = "cpu",
                           mode: str = "quick"):
    """Run complete GRAVITY experiment"""
    
    print("\n" + "="*80)
    print(" "*15 + "GRAVITY: BEST SETTINGS EXPERIMENT")
    print("="*80)
    
    device = torch.device(device)
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_name.upper()}")
    try:
        loader = ld()
        data = loader.pyg_social_net(name=dataset_name)
    except Exception as e:
        print(f"Error: {e}")
        return None
    
    print(f"  Vertices: {data.num_nodes}")
    print(f"  Edges: {data.edge_index.shape[1] // 2}")
    print(f"  Classes: {data.y.max().item() + 1}")
    
    # Ensure masks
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
    
    # Compute social ties
    print(f"\nComputing social ties...")
    class Args:
        train_ratio = 0.7
        val_ratio = 0.15
        test_ratio = 0.15
        mode = "random"
        hidden_dim = 64
    
    social_ties = compute_social_tie(data, device, Args())
    if isinstance(social_ties, tuple):
        social_ties = social_ties[0]
    
    print(f"✓ Social ties computed: {social_ties.shape}")
    
    # Find best settings
    search_results = find_best_settings(
        data, social_ties, data.train_mask, data.val_mask,
        device=device, mode=mode
    )
    
    best_config = search_results['best']
    
    # Train final model with best settings
    print(f"\n{'='*70}")
    print("Training Final Model with BEST Settings")
    print(f"{'='*70}\n")
    
    final_model = EnhancedGRAVITY(
        input_dim=data.x.shape[1],
        hidden_dim=best_config['hidden_dim'],
        output_dim=best_config['output_dim'],
        num_classes=data.y.max().item() + 1,
        num_layers=3,
        lambda_param=best_config['lambda'],
        gamma_param=best_config['gamma']
    ).to(device)
    
    final_model, history = train_gravity_detailed(
        final_model, data, social_ties,
        data.train_mask, data.val_mask,
        epochs=200, lr=0.01, gamma=best_config['gamma'], device=device
    )
    
    # Visualizations
    print(f"\n{'='*70}")
    print("Generating Visualizations")
    print(f"{'='*70}\n")
    
    save_dir = f"figures/{dataset_name}_BEST_lambda{best_config['lambda']}_gamma{best_config['gamma']}"
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Final embeddings
    print("1. Plotting final embeddings...")
    z_2d, sil_score = plot_final_embeddings(
        final_model, data, social_ties, device, save_dir
    )
    
    # 2. Theorem 2 visualization
    print("2. Plotting Theorem 2 analysis...")
    theorem2_metrics = plot_theorem_2_detailed(
        final_model, data, social_ties, device, save_dir
    )
    
    # Summary
    print(f"\n{'='*80}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*80}")
    
    print(f"\nBest Settings:")
    print(f"  λ = {best_config['lambda']}")
    print(f"  γ = {best_config['gamma']}")
    print(f"  Hidden = {best_config['hidden_dim']}")
    print(f"  Output = {best_config['output_dim']}")
    
    print(f"\nFinal Performance:")
    print(f"  Validation Accuracy: {history['val_acc'][-1]:.4f}")
    print(f"  Silhouette Score:    {history['silhouette_score'][-1]:.4f}")
    
    print(f"\nTheorem 2 Validation:")
    print(f"  Intra-class:    {theorem2_metrics['intra_mean']:.4f}")
    print(f"  Inter-class:    {theorem2_metrics['inter_mean']:.4f}")
    print(f"  Margin Δ:       {theorem2_metrics['separation_margin']:.4f}")
    print(f"  Valid:          {'✓ YES' if theorem2_metrics['separation_margin'] > 0 else '✗ NO'}")
    
    print(f"\n✓ Visualizations saved to: {save_dir}/")
    print(f"{'='*80}\n")
    
    return {
        'best_config': best_config,
        'history': history,
        'theorem2_metrics': theorem2_metrics,
        'save_dir': save_dir
    }


#############################################################################
# MAIN
#############################################################################

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="GRAVITY Best Settings (Standalone)")
    parser.add_argument("--dataset", type=str, default="Cora",
                       choices=["karate", "cora", "citeseer", "pubmed"])
    parser.add_argument("--device", type=str,
                       default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", type=str, default="quick",
                       choices=["quick", "comprehensive"])
    
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")
    
    try:
        results = run_complete_experiment(
            dataset_name=args.dataset,
            device=args.device,
            mode=args.mode
        )
        
        print("\n✓✓✓ SUCCESS ✓✓✓\n")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()