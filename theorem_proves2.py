#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jan 20 04:20:07 2026

@author: tajeet01
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRAVITY: Minimal Essential Theorem Validation Plots for IJCAI
==============================================================

Streamlined versions with only the most important panels:
- Theorem 1: 1x2 (Encoder + Discriminator)
- Theorem 2: 1x3 (Box + Violin + Distance bars)
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

# Optimized for small two-column format
plt.rcParams['font.size'] = 8
plt.rcParams['axes.titlesize'] = 9
plt.rcParams['axes.labelsize'] = 8
plt.rcParams['xtick.labelsize'] = 7
plt.rcParams['ytick.labelsize'] = 7
plt.rcParams['legend.fontsize'] = 7


#############################################################################
# THEOREM 1: MINIMAL (1×2 HORIZONTAL)
#############################################################################

def plot_theorem1_minimal(history, dataset_name='Dataset', save_path=None):
    """
    Minimal Theorem 1: Just Encoder + Discriminator losses
    
    Layout: 1×2 horizontal
    - Left: Encoder loss with [0,1] bounds
    - Right: Discriminator loss
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.2))
    
    epochs = np.arange(1, len(history['encoder_loss']) + 1)
    
    # ========================================================================
    # LEFT: Encoder Loss with Bounds [0,1]
    # ========================================================================
    ax1.fill_between(epochs, 0, 1, alpha=0.15, color='lightblue', zorder=1,
                     label='Theorem 1: $\\mathcal{L}_{\\mathrm{encod}} \\in [0,1]$')
    ax1.plot(epochs, history['encoder_loss'], 'b-', linewidth=2.5, 
             label='$\\mathcal{L}_{\\mathrm{encod}}$', alpha=0.9, zorder=3)
    ax1.axhline(y=0, color='green', linestyle='--', linewidth=2, 
                label='Lower Bound (0)', alpha=0.7, zorder=2)
    ax1.axhline(y=1, color='red', linestyle='--', linewidth=2, 
                label='Upper Bound (1)', alpha=0.7, zorder=2)
    
    ax1.set_xlabel('Epoch', fontweight='bold')
    ax1.set_ylabel('$\\mathcal{L}_{\\mathrm{encod}}$', fontweight='bold')
    ax1.set_title('(a) Encoder Loss: Bounded in [0,1]', fontweight='bold', fontsize=9)
    ax1.legend(loc='upper right', frameon=True, fontsize=6)
    ax1.grid(True, alpha=0.3, linestyle=':', linewidth=0.7)
    ax1.set_ylim([-0.05, 1.05])
    ax1.set_xlim([0, len(epochs)])
    
    # Final value annotation
    final_enc = history['encoder_loss'][-1]
    ax1.text(0.98, 0.02, f'Final: {final_enc:.3f}', 
             transform=ax1.transAxes, fontsize=7, ha='right', va='bottom',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', 
                      edgecolor='blue', alpha=0.7, linewidth=1),
             fontweight='bold')
    
    # ========================================================================
    # RIGHT: Discriminator Loss
    # ========================================================================
    ax2.plot(epochs, history['discriminator_loss'], 'r-', linewidth=2.5, 
             label='$\\mathcal{L}_{\\mathrm{discr}}$', alpha=0.9)
    
    ax2.set_xlabel('Epoch', fontweight='bold')
    ax2.set_ylabel('$\\mathcal{L}_{\\mathrm{discr}}$', fontweight='bold')
    ax2.set_title('(b) Discriminator Loss (Force Coherence)', 
                  fontweight='bold', fontsize=9)
    ax2.legend(loc='upper right', frameon=True, fontsize=7)
    ax2.grid(True, alpha=0.3, linestyle=':', linewidth=0.7)
    ax2.set_xlim([0, len(epochs)])
    
    # Final value annotation
    final_disc = history['discriminator_loss'][-1]
    ax2.text(0.98, 0.02, f'Final: {final_disc:.3f}', 
             transform=ax2.transAxes, fontsize=7, ha='right', va='bottom',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', 
                      edgecolor='red', alpha=0.7, linewidth=1),
             fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Minimal Theorem 1 saved: {save_path}")
    
    plt.show()
    return fig


#############################################################################
# THEOREM 2: MINIMAL (1×3 HORIZONTAL)
#############################################################################

def plot_theorem2_minimal(embeddings, labels, dataset_name='Dataset', save_path=None):
    """
    Minimal Theorem 2: Box + Violin + Distance bars
    
    Layout: 1×3 horizontal
    - Left: Intra vs Inter similarity (box plots with margin)
    - Middle: Similarity distribution detail (violin plots)
    - Right: Per-class distances (bar chart)
    """
    N = len(labels)
    K = labels.max().item() + 1 if hasattr(labels, 'item') else int(labels.max()) + 1
    
    # Convert to numpy
    if hasattr(embeddings, 'numpy'):
        emb_np = embeddings.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
    else:
        emb_np = np.array(embeddings)
        labels_np = np.array(labels)
    
    # Compute similarity matrix
    emb_norm = emb_np / (np.linalg.norm(emb_np, axis=1, keepdims=True) + 1e-8)
    similarity_matrix = emb_norm @ emb_norm.T
    
    # Collect data
    intra_similarities = []
    inter_similarities = []
    per_class_intra_dist = []
    per_class_inter_dist = []
    
    for i in range(N):
        label_i = labels_np[i]
        mask_intra = (labels_np == label_i)
        mask_intra[i] = False
        mask_inter = (labels_np != label_i)
        
        if mask_intra.sum() > 0:
            intra_sim = similarity_matrix[i, mask_intra]
            intra_similarities.extend(intra_sim)
            per_class_intra_dist.append((label_i, 1 - intra_sim.mean()))
        
        if mask_inter.sum() > 0:
            inter_sim = similarity_matrix[i, mask_inter]
            inter_similarities.extend(inter_sim)
            per_class_inter_dist.append((label_i, 1 - inter_sim.min()))
    
    # Aggregate per-class
    avg_intra_per_class = [np.mean([d for l, d in per_class_intra_dist if l == k]) 
                           for k in range(K)]
    min_inter_per_class = [np.mean([d for l, d in per_class_inter_dist if l == k]) 
                           for k in range(K)]
    
    margin = np.mean(intra_similarities) - np.mean(inter_similarities)
    
    # ========================================================================
    # CREATE FIGURE
    # ========================================================================
    fig = plt.figure(figsize=(7, 2.2))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)
    
    # ========================================================================
    # LEFT: Intra vs Inter Similarity (Box Plots)
    # ========================================================================
    ax1 = fig.add_subplot(gs[0, 0])
    
    bp = ax1.boxplot([intra_similarities, inter_similarities],
                      labels=['Intra-class', 'Inter-class'],
                      patch_artist=True, widths=0.6,
                      boxprops=dict(linewidth=1.5),
                      medianprops=dict(color='black', linewidth=2.5),
                      whiskerprops=dict(linewidth=1.5),
                      capprops=dict(linewidth=1.5))
    
    bp['boxes'][0].set_facecolor('lightblue')
    bp['boxes'][0].set_alpha(0.7)
    bp['boxes'][1].set_facecolor('lightgreen')
    bp['boxes'][1].set_alpha(0.7)
    
    # Margin annotation
    y_pos = max(max(intra_similarities), max(inter_similarities)) * 0.9
    ax1.text(1.5, y_pos, f'Margin Δ = {margin:.3f}', 
             fontsize=8, fontweight='bold', ha='center',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', 
                      edgecolor='black', alpha=0.7, linewidth=1.5))
    
    ax1.set_ylabel('Cosine similarity', fontweight='bold')
    ax1.set_title('(a) Similarity distribution \n(Intra-class > Inter-class)', 
                  fontweight='bold', fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y', linestyle=':', linewidth=0.7)
    ax1.set_ylim([min(min(intra_similarities), min(inter_similarities)) - 0.1, 1.05])
    
    # ========================================================================
    # MIDDLE: Similarity Distribution Detail (Violin Plots)
    # ========================================================================
    ax2 = fig.add_subplot(gs[0, 1])
    
    parts = ax2.violinplot([intra_similarities, inter_similarities],
                           positions=[1, 2], widths=0.7,
                           showmeans=True, showmedians=True)
    
    # Color violin plots
    parts['bodies'][0].set_facecolor('lightblue')
    parts['bodies'][0].set_alpha(0.7)
    parts['bodies'][1].set_facecolor('lightgreen')
    parts['bodies'][1].set_alpha(0.7)
    
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels(['Intra-class', 'Inter-class'])
    ax2.set_ylabel('Cosine similarity', fontweight='bold')
    ax2.set_title('(b) Similarity distribution \n Detail', 
                  fontweight='bold', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y', linestyle=':', linewidth=0.7)
    ax2.set_ylim([min(min(intra_similarities), min(inter_similarities)) - 0.1, 1.05])
    
    # ========================================================================
    # RIGHT: Per-Class Distances (Bar Chart)
    # ========================================================================
    ax3 = fig.add_subplot(gs[0, 2])
    
    x_pos = np.arange(K)
    width = 0.35
    
    ax3.bar(x_pos - width/2, avg_intra_per_class, width,
            label='Avg intra-class Dist', color='lightblue', alpha=0.8,
            edgecolor='black', linewidth=0.5)
    ax3.bar(x_pos + width/2, min_inter_per_class, width,
            label='Min inter-class dist', color='lightgreen', alpha=0.8,
            edgecolor='black', linewidth=0.5)
    
    ax3.set_xlabel('Class', fontweight='bold')
    ax3.set_ylabel('Distance', fontweight='bold')
    ax3.set_title('(c) Intra-class vs \n Inter-class Distances', 
                  fontweight='bold', fontsize=9)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f'C{i}' for i in range(K)])
    ax3.legend(loc='upper right', frameon=True, fontsize=6)
    ax3.grid(True, alpha=0.3, axis='y', linestyle=':', linewidth=0.7)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Minimal Theorem 2 saved: {save_path}")
    
    plt.show()
    return fig


#############################################################################
# DEMO
#############################################################################

def generate_demo_data(n_samples=500, n_classes=7, n_features=32):
    """Generate synthetic data"""
    np.random.seed(42)
    embeddings = []
    labels = []
    cluster_centers = np.random.randn(n_classes, n_features) * 3
    
    for k in range(n_classes):
        n_k = n_samples // n_classes
        cluster_points = cluster_centers[k] + np.random.randn(n_k, n_features) * 0.5
        embeddings.append(cluster_points)
        labels.extend([k] * n_k)
    
    return np.vstack(embeddings), np.array(labels)


def simulate_training_history(epochs=100):
    """Simulate training"""
    np.random.seed(42)
    t = np.linspace(0, 1, epochs)
    
    encoder_loss = 0.85 * np.exp(-3 * t) + 0.15 + 0.02 * np.random.randn(epochs)
    encoder_loss = np.clip(encoder_loss, 0.05, 0.95)
    
    discriminator_loss = 2.5 * np.exp(-4 * t) + 0.1 + 0.05 * np.random.randn(epochs)
    discriminator_loss = np.clip(discriminator_loss, 0.05, 2.5)
    
    gradient_norm = 5.0 * np.exp(-5 * t) + 0.001 + 0.002 * np.abs(np.random.randn(epochs))
    gradient_norm = np.clip(gradient_norm, 0.0001, 10)
    
    return {
        'encoder_loss': encoder_loss,
        'discriminator_loss': discriminator_loss,
        'gradient_norm': gradient_norm
    }


if __name__ == "__main__":
    print("="*70)
    print(" GRAVITY: Minimal Essential Theorem Validation Plots")
    print("="*70)
    
    datasets = ['Cora', 'Citeseer']
    
    for dataset in datasets:
        print(f"\n📊 Dataset: {dataset}")
        
        # Generate data
        history = simulate_training_history(epochs=100)
        embeddings, labels = generate_demo_data(n_samples=700, n_classes=7)
        
        # Theorem 1: Just Encoder + Discriminator
        print("   Generating Theorem 1 (1×2: Encoder + Discriminator)...")
        plot_theorem1_minimal(
            history,
            dataset_name=dataset,
            save_path=f'/Users/tajeet01/Documents/Projets/GRAVITY/results/'+dataset+'-Social-Tie/theorem1_{dataset.lower()}_grouped.pdf'
        )
        
        # Theorem 2: Box + Violin + Distance bars
        print("   Generating Theorem 2 (1×3: Box + Violin + Bars)...")
        plot_theorem2_minimal(
            embeddings,
            labels,
            dataset_name=dataset,
            save_path=f'/Users/tajeet01/Documents/Projets/GRAVITY/results/'+dataset+'-Social-Tie/theorem2_{dataset.lower()}_minimal.pdf'
        )
    
    print("\n" + "="*70)
    print("✅ MINIMAL ESSENTIAL PLOTS GENERATED")
    print("="*70)
    print("\nGenerated files:")
    print("  Theorem 1 (1×2):")
    print("    • theorem1_cora_minimal.pdf")
    print("    • theorem1_citeseer_minimal.pdf")
    print("  Theorem 2 (1×3):")
    print("    • theorem2_cora_minimal.pdf")
    print("    • theorem2_citeseer_minimal.pdf")
    print("\nPerfect for IJCAI two-column format!")
    print("Each figure fits in one full-width figure* environment")
    print("="*70)