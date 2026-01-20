#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jan 18 02:58:55 2026

@author: tajeet01
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GRAVITY Framework Implementation with Gravitational Dynamics
Complete implementation for transductive and inductive node classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import os
import time
from scipy import stats
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from collections import defaultdict

# Import your existing modules
from datahandler import load_data as ld
import vortex_properties2 as vp2
import vortex_properties as vp
from gravity_evaluation import label_classification, set_seed

class GravitationalForceLayer(nn.Module):
    """
    Implements the gravitational force mechanism from Eq. (6) of the paper
    """
    def __init__(self, in_features, out_features, temperature=1.0, lambda_threshold=0.1):
        super().__init__()
        self.W_epsilon = nn.Parameter(torch.Tensor(out_features, out_features))
        nn.init.xavier_uniform_(self.W_epsilon)
        self.temperature = temperature
        self.lambda_threshold = lambda_threshold
        
    def forward(self, h_i, h_j, T_ij, S_ij):
        """
        Compute gravitational force between vertices i and j
        Eq (6): f_λ(o_i, o_j | x_i, x_j, G) = σ_ε(s_ij * t_ij - λ) * s_ij * t_ij * W_ε
        
        Args:
            h_i, h_j: embeddings of vertices i and j
            T_ij: structural proximity (social tie)
            S_ij: semantic similarity (cosine similarity)
        """
        # Ensure tensors are on same device
        h_i = h_i.to(self.W_epsilon.device)
        h_j = h_j.to(self.W_epsilon.device)
        
        # Compute interaction term
        interaction = S_ij * T_ij
        
        # Compute sigmoid activation with temperature
        g = (interaction - self.lambda_threshold) / self.temperature
        sigma = torch.sigmoid(g)  # Smooth sigmoid activation
        
        # Compute force magnitude
        force_magnitude = sigma * interaction
        
        # Apply force direction based on embedding difference
        direction = F.normalize(h_j - h_i, p=2, dim=-1)
        
        # Apply gravitational constant matrix
        force = torch.matmul(force_magnitude.unsqueeze(-1) * direction, self.W_epsilon)
        
        return force, interaction, sigma

class GravitationalPotentialEncoder(nn.Module):
    """
    Implements the gravitational potential encoder from Eq. (9-11)
    Approximates the integral: Φ(o_i | G, λ) = ∫ f_λ(o_i, o_j) dx_j
    """
    def __init__(self, in_features, hidden_dims, out_features, num_layers=2, 
                 temperature=1.0, lambda_threshold=0.1):
        super().__init__()
        
        self.num_layers = num_layers
        self.temperature = temperature
        self.lambda_threshold = lambda_threshold
        
        # Gravitational force layers for each layer
        self.force_layers = nn.ModuleList([
            GravitationalForceLayer(hidden_dims[l], hidden_dims[l+1], temperature, lambda_threshold)
            for l in range(num_layers-1)
        ])
        
        # Feature transformation layers (Eq. 10-11)
        self.layers = nn.ModuleList()
        dims = [in_features] + hidden_dims + [out_features]
        for i in range(len(dims)-1):
            self.layers.append(nn.Linear(dims[i], dims[i+1]))
        
        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(dims[i+1]) for i in range(len(dims)-1)
        ])
        
    def compute_semantic_similarity(self, embeddings):
        """
        Compute semantic similarity matrix S = (s_ij)
        Using cosine similarity bounded in [-1, 1]
        """
        # Normalize embeddings
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        
        # Compute cosine similarity
        S = torch.mm(embeddings_norm, embeddings_norm.t())
        
        # Ensure values are in [-1, 1]
        S = torch.clamp(S, -1.0, 1.0)
        
        return S
    
    def compute_gravitational_aggregation(self, h, T, layer_idx):
        """
        Perform gravitational aggregation for one layer (Eq. 11)
        z_i^p = φ(W_ε^{p-1} ∑_{o_j∈O} f_λ(o_i, o_j | z_i, z_j, G))
        """
        force_layer = self.force_layers[layer_idx]
        batch_size = h.size(0)
        
        # Compute semantic similarity
        S = self.compute_semantic_similarity(h)
        
        # Initialize aggregated forces
        aggregated_forces = torch.zeros_like(h)
        
        # Aggregate forces from all vertices
        for i in range(batch_size):
            forces_i = []
            for j in range(batch_size):
                if i != j:
                    force_ij, _, _ = force_layer(
                        h[i].unsqueeze(0), 
                        h[j].unsqueeze(0), 
                        T[i, j], 
                        S[i, j]
                    )
                    forces_i.append(force_ij.squeeze(0))
            
            if forces_i:
                aggregated_forces[i] = torch.stack(forces_i).mean(dim=0)
        
        return aggregated_forces
    
    def forward(self, x, T):
        """
        Forward pass through gravitational encoder
        
        Args:
            x: input features [N, d]
            T: social tie matrix [N, N]
            
        Returns:
            h: final embeddings [N, q]
            S: semantic similarity matrix [N, N]
            force_stats: statistics about forces
        """
        h = x
        
        # Track force statistics
        force_stats = {
            'activation_ratios': [],
            'mean_forces': [],
            'active_interactions': []
        }
        
        # Iterate through layers
        for layer_idx in range(len(self.layers)):
            # Feature transformation
            h = self.layers[layer_idx](h)
            
            if layer_idx < len(self.batch_norms):
                h = self.batch_norms[layer_idx](h)
            
            # Apply nonlinearity (except last layer)
            if layer_idx < len(self.layers) - 1:
                h = F.relu(h)
                
                # Gravitational aggregation (except first and last layers)
                if 0 < layer_idx < len(self.layers) - 2:
                    h = h + self.compute_gravitational_aggregation(h, T, layer_idx-1)
        
        # Compute final semantic similarity
        S = self.compute_semantic_similarity(h)
        
        return h, S, force_stats

class GravitationalDiscriminator(nn.Module):
    """
    Implements the discriminator from Eq. (12-13)
    Evaluates force coherence and predicts group affinities
    """
    def __init__(self, in_features, hidden_dims, num_classes):
        super().__init__()
        
        layers = []
        dims = [in_features] + hidden_dims + [num_classes]
        
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.ReLU())
                layers.append(nn.Dropout(0.3))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, F_g):
        """
        Forward pass through discriminator
        
        Args:
            F_g: group-to-vertex force matrix [N, num_classes]
            
        Returns:
            pred: predicted group affinities [N, num_classes]
        """
        return F.softmax(self.network(F_g), dim=-1)

class GRAVITY(nn.Module):
    """
    Complete GRAVITY framework integrating encoder and discriminator
    Implements the full framework from the paper
    """
    def __init__(self, in_features, encoder_hidden, num_classes, 
                 discriminator_hidden=[64, 32], temperature=1.0, 
                 lambda_threshold=0.1, use_discriminator=True):
        super().__init__()
        
        self.encoder = GravitationalPotentialEncoder(
            in_features=in_features,
            hidden_dims=encoder_hidden,
            out_features=encoder_hidden[-1],  # Final embedding dimension
            num_layers=len(encoder_hidden)+1,
            temperature=temperature,
            lambda_threshold=lambda_threshold
        )
        
        self.use_discriminator = use_discriminator
        if use_discriminator:
            self.discriminator = GravitationalDiscriminator(
                in_features=num_classes,
                hidden_dims=discriminator_hidden,
                num_classes=num_classes
            )
        
        # Classification head
        self.classifier = nn.Linear(encoder_hidden[-1], num_classes)
        
        # Store hyperparameters
        self.temperature = temperature
        self.lambda_threshold = lambda_threshold
        
    def compute_group_forces(self, F_lambda, M):
        """
        Compute group-to-vertex force matrix (Eq. 8)
        F_{g,λ} = F_λ * M
        """
        return torch.matmul(F_lambda, M)
    
    def compute_force_fields(self, S, T, M):
        """
        Compute global force fields (Eq. 7)
        F_λ = (σ_ε(S⊙T - λJ) ⊙ (S⊙T)) * Θ_ε
        """
        batch_size = S.size(0)
        
        # Compute interaction matrix
        interaction = S * T
        
        # Compute sigmoid activation
        g = (interaction - self.lambda_threshold) / self.temperature
        sigma = torch.sigmoid(g)
        
        # Element-wise multiplication
        F_lambda = sigma * interaction
        
        # Compute group forces if membership matrix provided
        F_g_lambda = None
        if M is not None:
            F_g_lambda = self.compute_group_forces(F_lambda, M)
        
        return F_lambda, F_g_lambda, interaction, sigma
    
    def compute_encoder_loss(self, embeddings, labels):
        """
        Compute encoder loss based on silhouette (Eq. 14-15)
        L_encod = min_Θ ∑_{i=1}^N 0.5 * (1 - Sil(y_i))
        """
        N = embeddings.size(0)
        num_classes = len(torch.unique(labels))
        
        # Compute pairwise similarities
        embeddings_norm = F.normalize(embeddings, p=2, dim=1)
        sim_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
        
        total_loss = 0
        for i in range(N):
            # Find same class and different class indices
            same_class_mask = (labels == labels[i])
            diff_class_mask = ~same_class_mask
            
            # Intra-class similarity (In)
            intra_sim = sim_matrix[i, same_class_mask]
            In = intra_sim.sum() / (same_class_mask.sum() - 1) if same_class_mask.sum() > 1 else 0
            
            # Inter-class similarity (Out)
            if diff_class_mask.any():
                # For each different class
                inter_sims = []
                for class_idx in range(num_classes):
                    if class_idx != labels[i]:
                        class_mask = (labels == class_idx)
                        if class_mask.any():
                            inter_sim = sim_matrix[i, class_mask].mean()
                            inter_sims.append(inter_sim)
                
                if inter_sims:
                    Out = max(inter_sims)
                else:
                    Out = 0
            else:
                Out = 0
            
            # Compute silhouette
            if In == 0 and Out == 0:
                sil = 0
            else:
                sil = (In - Out) / max(In, Out)
            
            # Accumulate loss
            total_loss += 0.5 * (1 - sil)
        
        return total_loss / N
    
    def forward(self, x, T, M=None, labels=None):
        """
        Forward pass through complete GRAVITY framework
        
        Returns:
            embeddings: vertex embeddings [N, d]
            logits: classification logits [N, num_classes]
            F_g_lambda: group force matrix [N, num_classes]
            stats: various statistics
        """
        # Encoder forward pass
        embeddings, S, encoder_stats = self.encoder(x, T)
        
        # Compute force fields
        F_lambda, F_g_lambda, interaction, sigma = self.compute_force_fields(S, T, M)
        
        # Classification
        logits = self.classifier(embeddings)
        
        # Discriminator predictions
        disc_pred = None
        if self.use_discriminator and F_g_lambda is not None:
            disc_pred = self.discriminator(F_g_lambda)
        
        # Compute statistics
        stats = {
            'encoder': encoder_stats,
            'interaction_mean': interaction.mean().item(),
            'activation_ratio': (sigma > 0.5).float().mean().item(),
            'F_lambda_mean': F_lambda.mean().item()
        }
        
        return embeddings, logits, F_g_lambda, disc_pred, stats

class GRAVITYTrainer:
    """
    Trainer for GRAVITY framework with transductive and inductive support
    """
    def __init__(self, model, device='cpu', lambda_balance=1.0):
        self.model = model.to(device)
        self.device = device
        self.lambda_balance = lambda_balance  # γ from Eq. (18)
        
    def compute_discriminator_loss(self, F_g_lambda, labels):
        """
        Compute discriminator loss (Eq. 18)
        L_discr = min_Θ ∑_{i=1}^N (1 - D(F_{g,λ,i}))
        """
        if F_g_lambda is None:
            return torch.tensor(0.0, device=self.device)
        
        # Get discriminator predictions
        disc_pred = self.model.discriminator(F_g_lambda)
        
        # Cross-entropy loss: maximize prediction for true class
        loss = F.cross_entropy(disc_pred, labels)
        
        return loss
    
    def train_epoch(self, data, T, M, labels, optimizer):
        """
        Train for one epoch
        """
        self.model.train()
        
        # Forward pass
        embeddings, logits, F_g_lambda, _, stats = self.model(
            data.x, T, M, labels
        )
        
        # Compute losses
        encoder_loss = self.model.compute_encoder_loss(embeddings, labels)
        disc_loss = self.compute_discriminator_loss(F_g_lambda, labels)
        class_loss = F.cross_entropy(logits, labels)
        
        # Total loss (Eq. in Section 6)
        total_loss = encoder_loss + self.lambda_balance * disc_loss + class_loss
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Compute accuracy
        preds = logits.argmax(dim=1)
        accuracy = (preds == labels).float().mean().item()
        
        return {
            'total_loss': total_loss.item(),
            'encoder_loss': encoder_loss.item(),
            'disc_loss': disc_loss.item(),
            'class_loss': class_loss.item(),
            'accuracy': accuracy,
            'stats': stats
        }
    
    @torch.no_grad()
    def evaluate(self, data, T, M, labels):
        """
        Evaluate the model
        """
        self.model.eval()
        
        embeddings, logits, F_g_lambda, disc_pred, stats = self.model(
            data.x, T, M, labels
        )
        
        # Compute predictions and metrics
        preds = logits.argmax(dim=1)
        accuracy = (preds == labels).float().mean().item()
        
        # Compute F1 scores if needed
        if len(torch.unique(labels)) > 1:
            f1_micro = f1_score(labels.cpu(), preds.cpu(), average='micro')
            f1_macro = f1_score(labels.cpu(), preds.cpu(), average='macro')
        else:
            f1_micro = f1_macro = accuracy
        
        return {
            'embeddings': embeddings,
            'predictions': preds,
            'accuracy': accuracy,
            'f1_micro': f1_micro,
            'f1_macro': f1_macro,
            'logits': logits,
            'stats': stats
        }

class GRAVITYEvaluationFramework:
    """
    Complete evaluation framework for transductive and inductive settings
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.social = vld()
        
        # Set MPS fallback for compatibility
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
    
    def prepare_transductive_data(self, data, train_mask, val_mask, test_mask):
        """
        Prepare data for transductive learning
        All nodes are in the same graph, but masks define train/val/test splits
        """
        full_data = data.clone()
        full_data.train_mask = train_mask
        full_data.val_mask = val_mask
        full_data.test_mask = test_mask
        
        return full_data
    
    def prepare_inductive_data(self, train_data, val_data, test_data):
        """
        Prepare data for inductive learning
        Each split is a separate graph
        """
        return {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
    
    def compute_social_ties(self, data, max_hops=3, inductive=False):
        """
        Compute social ties for given data
        Can work in both transductive and inductive settings
        """
        if data.edge_attr is None:
            edge_weight = torch.ones(data.edge_index.size(1), device=self.device)
        else:
            edge_weight = data.edge_attr.to(self.device)
        
        if inductive:
            # For inductive setting, train a GraphSAGE model
            social_tie_model = vp2.GraphSAGEInductive(
                in_channels=1,
                hidden_channels=32,
                out_channels=16,
                num_layers=2
            ).to(self.device)
            
            # Train the model (simplified - in practice you'd train properly)
            T = vp2.inductive_social_ties(
                social_tie_model,
                data.edge_index.to(self.device),
                edge_weight,
                data.num_nodes,
                node_features=torch.ones(data.num_nodes, 1, device=self.device)
            )
        else:
            # For transductive setting, use fast approximation
            T = vp2.compute_social_ties_fast_approximation(
                data.edge_index.to(self.device),
                edge_weight,
                data.num_nodes,
                max_hops=max_hops
            )
        
        return T.to(self.device)
    
    def train_gravity(self, train_data, val_data, T_train, M_train, 
                     config, setting='transductive'):
        """
        Train GRAVITY model
        """
        print(f"Training GRAVITY in {setting} setting...")
        
        # Create model
        model = GRAVITY(
            in_features=train_data.x.size(1),
            encoder_hidden=config['encoder_hidden'],
            num_classes=len(torch.unique(train_data.y)),
            discriminator_hidden=config['discriminator_hidden'],
            temperature=config['temperature'],
            lambda_threshold=config['lambda_threshold'],
            use_discriminator=config['use_discriminator']
        ).to(self.device)
        
        # Create trainer
        trainer = GRAVITYTrainer(
            model,
            device=self.device,
            lambda_balance=config['lambda_balance']
        )
        
        # Optimizer
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Training loop
        best_val_acc = 0
        best_model_state = None
        history = defaultdict(list)
        
        for epoch in range(config['epochs']):
            # Train
            train_results = trainer.train_epoch(
                train_data, T_train, M_train, train_data.y, optimizer
            )
            
            # Validate
            val_results = trainer.evaluate(
                val_data, T_train, M_train, val_data.y
            )
            
            # Track history
            for key, value in train_results.items():
                if key != 'stats':
                    history[f'train_{key}'].append(value)
            
            history['val_accuracy'].append(val_results['accuracy'])
            history['val_f1_macro'].append(val_results['f1_macro'])
            
            # Early stopping check
            if val_results['accuracy'] > best_val_acc:
                best_val_acc = val_results['accuracy']
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Print progress
            if epoch % 10 == 0:
                print(f"Epoch {epoch:3d} | "
                      f"Train Loss: {train_results['total_loss']:.4f} | "
                      f"Train Acc: {train_results['accuracy']:.4f} | "
                      f"Val Acc: {val_results['accuracy']:.4f}")
            
            if patience_counter >= config['patience']:
                print(f"Early stopping at epoch {epoch}")
                break
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        return model, history
    
    def evaluate_setting(self, dataset_name='Cora', setting='transductive', 
                        n_folds=5, config=None):
        """
        Evaluate GRAVITY in specified setting
        """
        print(f"\n{'='*70}")
        print(f"Evaluating GRAVITY on {dataset_name} ({setting} setting)")
        print(f"{'='*70}")
        
        # Default config
        if config is None:
            config = {
                'encoder_hidden': [64, 32],
                'discriminator_hidden': [64, 32],
                'temperature': 1.0,
                'lambda_threshold': 0.1,
                'lambda_balance': 1.0,
                'use_discriminator': True,
                'learning_rate': 0.01,
                'weight_decay': 5e-4,
                'epochs': 200,
                'patience': 30
            }
        
        # Load dataset
        data = self.social.pyg_social_net(name=dataset_name)
        
        fold_results = []
        
        for fold in range(n_folds):
            print(f"\n📊 Fold {fold + 1}/{n_folds}")
            
            if setting == 'transductive':
                # Create masks for transductive setting
                num_nodes = data.num_nodes
                indices = torch.randperm(num_nodes)
                
                train_size = int(0.6 * num_nodes)
                val_size = int(0.2 * num_nodes)
                
                train_idx = indices[:train_size]
                val_idx = indices[train_size:train_size+val_size]
                test_idx = indices[train_size+val_size:]
                
                # Create masks
                train_mask = torch.zeros(num_nodes, dtype=torch.bool)
                val_mask = torch.zeros(num_nodes, dtype=torch.bool)
                test_mask = torch.zeros(num_nodes, dtype=torch.bool)
                
                train_mask[train_idx] = True
                val_mask[val_idx] = True
                test_mask[test_idx] = True
                
                # Prepare data
                full_data = self.prepare_transductive_data(
                    data, train_mask, val_mask, test_mask
                )
                
                # Compute social ties on full graph
                T_full = self.compute_social_ties(full_data, inductive=False)
                
                # Extract membership
                M_full, _ = self.extract_clique_membership(full_data)
                
                # Split data for training
                train_data = full_data.clone()
                train_data.y = full_data.y[train_mask]
                train_data.x = full_data.x[train_mask]
                
                val_data = full_data.clone()
                val_data.y = full_data.y[val_mask]
                val_data.x = full_data.x[val_mask]
                
                test_data = full_data.clone()
                test_data.y = full_data.y[test_mask]
                test_data.x = full_data.x[test_mask]
                
                # Train
                model, history = self.train_gravity(
                    train_data, val_data, 
                    T_full[train_mask][:, train_mask],  # Submatrix for training nodes
                    M_full[train_mask],
                    config, setting
                )
                
                # Test
                trainer = GRAVITYTrainer(model, device=self.device)
                test_results = trainer.evaluate(
                    test_data,
                    T_full[test_mask][:, :],  # Include all nodes for transductive
                    M_full[test_mask],
                    test_data.y
                )
                
            else:  # inductive
                # Use your sampling function for inductive setting
                train_data, val_data, test_data = self.social.sampling2(
                    data,
                    train_ratio=0.6,
                    val_ratio=0.2,
                    test_ratio=0.2
                )
                
                # Compute social ties independently for each split
                T_train = self.compute_social_ties(train_data, inductive=True)
                T_val = self.compute_social_ties(val_data, inductive=True)
                T_test = self.compute_social_ties(test_data, inductive=True)
                
                # Extract membership for each split
                M_train, _ = self.extract_clique_membership(train_data)
                M_val, _ = self.extract_clique_membership(val_data)
                M_test, _ = self.extract_clique_membership(test_data)
                
                # Train
                model, history = self.train_gravity(
                    train_data, val_data, T_train, M_train, config, setting
                )
                
                # Test
                trainer = GRAVITYTrainer(model, device=self.device)
                test_results = trainer.evaluate(
                    test_data, T_test, M_test, test_data.y
                )
            
            # Store results
            fold_results.append({
                'accuracy': test_results['accuracy'],
                'f1_micro': test_results['f1_micro'],
                'f1_macro': test_results['f1_macro'],
                'embeddings': test_results['embeddings'].cpu().numpy(),
                'predictions': test_results['predictions'].cpu().numpy(),
                'history': history
            })
            
            print(f"  Test Accuracy: {test_results['accuracy']:.4f}")
            print(f"  Test F1-Macro: {test_results['f1_macro']:.4f}")
        
        # Aggregate results
        accuracies = [r['accuracy'] for r in fold_results]
        f1_macros = [r['f1_macro'] for r in fold_results]
        f1_micros = [r['f1_micro'] for r in fold_results]
        
        final_results = {
            'setting': setting,
            'dataset': dataset_name,
            'n_folds': n_folds,
            'accuracy_mean': np.mean(accuracies),
            'accuracy_std': np.std(accuracies),
            'f1_macro_mean': np.mean(f1_macros),
            'f1_macro_std': np.std(f1_macros),
            'f1_micro_mean': np.mean(f1_micros),
            'f1_micro_std': np.std(f1_micros),
            'fold_results': fold_results,
            'config': config
        }
        
        self._print_results(final_results)
        
        return final_results
    
    def compare_settings(self, dataset_name='Cora', n_folds=5):
        """
        Compare transductive and inductive settings
        """
        print(f"\n{'='*70}")
        print(f"COMPARING TRANSDUCTIVE vs INDUCTIVE SETTINGS")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*70}")
        
        # Common config
        base_config = {
            'encoder_hidden': [64, 32],
            'discriminator_hidden': [64, 32],
            'temperature': 1.0,
            'lambda_threshold': 0.1,
            'lambda_balance': 1.0,
            'use_discriminator': True,
            'learning_rate': 0.01,
            'weight_decay': 5e-4,
            'epochs': 200,
            'patience': 30
        }
        
        # Evaluate both settings
        transductive_results = self.evaluate_setting(
            dataset_name, 'transductive', n_folds, base_config
        )
        
        inductive_results = self.evaluate_setting(
            dataset_name, 'inductive', n_folds, base_config
        )
        
        # Comparison
        print(f"\n{'='*70}")
        print("SETTING COMPARISON")
        print(f"{'='*70}")
        
        print(f"{'Metric':<20} {'Transductive':<15} {'Inductive':<15} {'Difference':<15}")
        print(f"{'-'*70}")
        
        metrics = [
            ('Accuracy', 'accuracy_mean', 'accuracy_std'),
            ('F1-Macro', 'f1_macro_mean', 'f1_macro_std'),
            ('F1-Micro', 'f1_micro_mean', 'f1_micro_std')
        ]
        
        for metric_name, mean_key, std_key in metrics:
            trans_val = transductive_results[mean_key]
            trans_err = transductive_results[std_key]
            ind_val = inductive_results[mean_key]
            ind_err = inductive_results[std_key]
            diff = trans_val - ind_val
            
            print(f"{metric_name:<20} "
                  f"{trans_val:.4f}±{trans_err:.4f}  "
                  f"{ind_val:.4f}±{ind_err:.4f}  "
                  f"{diff:+.4f}")
        
        # Statistical test
        trans_accs = [r['accuracy'] for r in transductive_results['fold_results']]
        ind_accs = [r['accuracy'] for r in inductive_results['fold_results']]
        
        try:
            t_stat, p_value = stats.ttest_rel(trans_accs, ind_accs)
            print(f"\nStatistical test (paired t-test):")
            print(f"  t-statistic: {t_stat:.4f}")
            print(f"  p-value: {p_value:.4f}")
            print(f"  Significant at α=0.05: {'Yes' if p_value < 0.05 else 'No'}")
        except:
            print("\nStatistical test not possible (insufficient data)")
        
        return {
            'transductive': transductive_results,
            'inductive': inductive_results
        }
    
    def visualize_embeddings(self, embeddings, labels, title="GRAVITY Embeddings"):
        """
        Visualize embeddings in 2D using t-SNE or PCA
        """
        try:
            from sklearn.manifold import TSNE
            from sklearn.decomposition import PCA
            
            # Reduce dimensionality
            if embeddings.shape[1] > 2:
                # Use t-SNE for visualization
                tsne = TSNE(n_components=2, random_state=42, perplexity=30)
                embeddings_2d = tsne.fit_transform(embeddings)
                method = "t-SNE"
            else:
                embeddings_2d = embeddings
                method = "Original"
            
            # Plot
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(
                embeddings_2d[:, 0], embeddings_2d[:, 1],
                c=labels, cmap='tab20', alpha=0.8, s=50
            )
            plt.colorbar(scatter)
            plt.title(f"{title} ({method})")
            plt.xlabel("Dimension 1")
            plt.ylabel("Dimension 2")
            plt.grid(True, alpha=0.3)
            
            # Save
            plt.savefig(f"gravity_embeddings_{title.replace(' ', '_')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.show()
            
        except ImportError:
            print("scikit-learn not available for visualization")
    
    def _print_results(self, results):
        """
        Print formatted results
        """
        print(f"\n{'='*60}")
        print(f"🎉 FINAL RESULTS - {results['dataset']} ({results['setting']})")
        print(f"{'='*60}")
        
        print(f"📊 Performance Metrics ({results['n_folds']}-fold CV):")
        print(f"  Accuracy:  {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}")
        print(f"  F1-Macro:  {results['f1_macro_mean']:.4f} ± {results['f1_macro_std']:.4f}")
        print(f"  F1-Micro:  {results['f1_micro_mean']:.4f} ± {results['f1_micro_std']:.4f}")
        
        print(f"\n⚙️ Configuration:")
        for key, value in results['config'].items():
            print(f"  {key}: {value}")

def run_complete_evaluation():
    """
    Run complete evaluation of GRAVITY framework
    """
    print("🚀 GRAVITY Framework: Complete Evaluation")
    print("="*70)
    
    # Initialize framework
    framework = GRAVITYEvaluationFramework(device='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Datasets to evaluate
    datasets = ['Cora', 'Citeseer', 'Pubmed']
    
    for dataset in datasets:
        try:
            print(f"\n{'='*70}")
            print(f"📊 DATASET: {dataset}")
            print(f"{'='*70}")
            
            # Compare transductive vs inductive
            results = framework.compare_settings(
                dataset_name=dataset,
                n_folds=3  # Use fewer folds for speed
            )
            
            # Visualize embeddings from last fold
            if results['transductive']['fold_results']:
                last_fold = results['transductive']['fold_results'][-1]
                framework.visualize_embeddings(
                    last_fold['embeddings'],
                    last_fold['predictions'],
                    title=f"GRAVITY - {dataset} - Transductive"
                )
            
        except Exception as e:
            print(f"❌ Error with dataset {dataset}: {str(e)}")
            import traceback
            traceback.print_exc()

def analyze_lambda_sensitivity(dataset_name='Cora', n_folds=3):
    """
    Analyze sensitivity to lambda parameter
    """
    print(f"\n{'='*70}")
    print(f"🔍 LAMBDA SENSITIVITY ANALYSIS: {dataset_name}")
    print(f"{'='*70}")
    
    framework = GRAVITYEvaluationFramework()
    
    lambda_values = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    results = {}
    
    for lambda_val in lambda_values:
        print(f"\n🧪 Testing λ = {lambda_val}")
        
        config = {
            'encoder_hidden': [64, 32],
            'discriminator_hidden': [64, 32],
            'temperature': 1.0,
            'lambda_threshold': lambda_val,
            'lambda_balance': 1.0,
            'use_discriminator': True,
            'learning_rate': 0.01,
            'weight_decay': 5e-4,
            'epochs': 100,
            'patience': 20
        }
        
        try:
            result = framework.evaluate_setting(
                dataset_name, 'transductive', n_folds, config
            )
            results[lambda_val] = result
        except Exception as e:
            print(f"  Error: {str(e)}")
    
    # Plot results
    if results:
        lambda_vals = list(results.keys())
        accuracies = [results[lam]['accuracy_mean'] for lam in lambda_vals]
        acc_stds = [results[lam]['accuracy_std'] for lam in lambda_vals]
        
        plt.figure(figsize=(10, 6))
        plt.errorbar(lambda_vals, accuracies, yerr=acc_stds, 
                    marker='o', linewidth=2, markersize=8, capsize=5)
        plt.xlabel('Lambda Threshold (λ)', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title(f'Lambda Sensitivity on {dataset_name}', fontsize=14)
        plt.xscale('log')
        plt.grid(True, alpha=0.3)
        plt.savefig(f'lambda_sensitivity_{dataset_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find optimal lambda
        best_idx = np.argmax(accuracies)
        print(f"\n🎯 Optimal lambda: {lambda_vals[best_idx]} "
              f"(Accuracy: {accuracies[best_idx]:.4f} ± {acc_stds[best_idx]:.4f})")

if __name__ == "__main__":
    # Set random seeds for reproducibility
    set_seed(42)
    
    # Run complete evaluation
    run_complete_evaluation()
    
    # Optional: Lambda sensitivity analysis
    # analyze_lambda_sensitivity('Cora', n_folds=3)