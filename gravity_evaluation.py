#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 08:12:53 2025

@author: tajeet01
"""

import torch.nn.functional as F
import torch
from datahandler import load_data as vld
import vortex_properties as vp
import vortex_properties2 as vp2
from vortex_neural_net import CGRL
from vortex_data_visualization import plot_node_features, plot_social_ties
import platform
import warnings
import os
import numpy as np
import gc
import random
from itertools import combinations
import model_grace as grace 
import train_grace
from sklearn.preprocessing import normalize, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
warnings.filterwarnings('ignore')

def get_optimal_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')

device = get_optimal_device()
print(f"Using device: {device}")
print(f"System: {platform.system()} {platform.machine()}")

# Set environment variable to disable MPS memory limit
os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'

def set_seed(seed=42):
    """Set random seed for reproducibility across all libraries"""
    # Python built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    
    # PyTorch CUDA (if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # for multi-GPU
        # Make CUDA operations deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # PyTorch MPS (if available)
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    
    # # Set environment variable for Python hash seed
    # os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"Random seed set to {seed} for reproducibility")

def get_full_edges(num_nodes):
    vec1, vec2 = [], []
    for u,v in combinations(range(num_nodes),2):
        vec1.append(u)
        vec2.append(v)
        vec1.append(v)
        vec2.append(u)
    return torch.tensor([vec1, vec2])

def label_classification(embeddings_train, embeddings_test, y_train, y_test):
    
    def prob_to_one_hot(y_pred):
        ret = np.zeros(y_pred.shape, dtype=bool)  # Fixed: use bool instead of np.bool
        indices = np.argmax(y_pred, axis=1)
        for i in range(y_pred.shape[0]):
            ret[i][indices[i]] = True
        return ret
    
    X_train = embeddings_train.detach().cpu().numpy()
    Y_train = y_train.detach().cpu().numpy()
    Y_train = Y_train.reshape(-1, 1)
    onehot_encoder = OneHotEncoder(categories='auto').fit(Y_train)
    Y_train = onehot_encoder.transform(Y_train).toarray().astype(bool)  # Fixed: use bool instead of np.bool
    
    X_test = embeddings_test.detach().cpu().numpy()
    Y_test = y_test.detach().cpu().numpy()
    Y_test = Y_test.reshape(-1, 1)
    onehot_encoder = OneHotEncoder(categories='auto').fit(Y_test)
    Y_test = onehot_encoder.transform(Y_test).toarray().astype(bool)  # Fixed: use bool instead of np.bool
    
    logreg = LogisticRegression(solver='liblinear')
    
    # Convert y_train and y_test to CPU and numpy if they're still tensors
    if hasattr(y_train, 'detach'):
        y_train_np = y_train.detach().cpu().numpy()
    else:
        y_train_np = y_train
        
    if hasattr(y_test, 'detach'):
        y_test_np = y_test.detach().cpu().numpy()
    else:
        y_test_np = y_test
    
    logreg.fit(X_train, y_train_np)
    y_pred = logreg.predict_proba(X_test)
    y_pred = prob_to_one_hot(y_pred)
    micro = f1_score(Y_test, y_pred, average="micro")
    macro = f1_score(Y_test, y_pred, average="macro")
    acc = accuracy_score(Y_test, y_pred)
    return {
        'F1Mi': micro,
        'F1Ma': macro,
        'Accuracy':acc
    }


def evaluate(
        data, 
        social_tie_model, 
        num_fold=5, 
        train_ratio=0.7, 
        val_ratio=0.15, 
        test_ratio=0.15, 
        n_epoch=50, 
        max_hops=3, 
        path_to_save='social_tie.pdf', 
        unseen_data=None, 
        seed=1042
        ):
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    
    # Memory management setup
    def clear_memory():
        """Clear GPU memory and run garbage collection"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        gc.collect()
    
    def move_to_device_safely(tensor, device):
        """Move tensor to device with memory management"""
        clear_memory()
        return tensor.to(device)
    
    # Check available memory and suggest batch processing if needed
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        print("Using MPS backend. Implementing memory optimization strategies...")
    
    social = vld()
    evalu = {'val_mae': [], 'val_mse': [], 'val_mape': [],
             'test_mae': [], 'test_mse': [], 'test_mape': []}
    best_model_state = None
    best_score = float('inf')
 
    print("="*60)
    print("CROSS-VALIDATION PHASE (Memory Optimized)")
    print("="*60)
    
    for fold in range(num_fold):
        print(f"\n--- Fold {fold + 1}/{num_fold} ---")
        
        # Clear memory & initialize fresh model
        clear_memory()
        model = social_tie_model.to(device)
        trainer = vp2.Trainer(model)
        
        # Sample stratified train/val/test splits
        train, val, test = social.sampling2(data, train_ratio=train_ratio, 
                                         val_ratio=val_ratio, test_ratio=test_ratio)
        
        # Move data to device safely
        train_edge_index = move_to_device_safely(train.edge_index, device)
        val_edge_index = move_to_device_safely(val.edge_index, device)
        test_edge_index = move_to_device_safely(test.edge_index, device)
        
        # Handle edge weights
        train_edge_weight = (move_to_device_safely(train.edge_attr, device) 
                            if train.edge_attr is not None else torch.ones(train.edge_index.size(1), device=device))
        val_edge_weight = (move_to_device_safely(val.edge_attr, device) 
                          if val.edge_attr is not None else torch.ones(val.edge_index.size(1), device=device))
        test_edge_weight = (move_to_device_safely(test.edge_attr, device) 
                           if test.edge_attr is not None else torch.ones(test.edge_index.size(1), device=device))
        
        # Compute ground truth social ties
        print("Computing social ties for train/val/test...")
        T_train = vp2.compute_social_ties_fast_approximation(train_edge_index, train_edge_weight, train.num_nodes, max_hops=max_hops)
        T_val = vp2.compute_social_ties_fast_approximation(val_edge_index, val_edge_weight, val.num_nodes, max_hops=max_hops)
        T_test = vp2.compute_social_ties_fast_approximation(test_edge_index, test_edge_weight, test.num_nodes, max_hops=max_hops)
        
        # Training loop
        print(f"Training on {train.num_nodes} nodes...")
        for epoch in range(n_epoch):
            if epoch % 10 == 0:
                clear_memory()
            loss = trainer.train_step(train, T_train)
            if epoch % 10 == 0:
                print(f"  Epoch {epoch}: Loss = {loss:.4f}")
        
        # --- Evaluation on BOTH Validation & Test Sets ---
        print("Evaluating on validation set...")
        val_mse, val_mape, val_mae = vp2.evaluate(model, val, T_val)
        print("Evaluating on test set...")
        test_mse, test_mape, test_mae = vp2.evaluate(model, test, T_test)
        
        # Store results for both val and test
        evalu['val_mae'].append(val_mae)
        evalu['val_mse'].append(val_mse)
        evalu['val_mape'].append(val_mape)
        evalu['test_mae'].append(test_mae)
        evalu['test_mse'].append(test_mse)
        evalu['test_mape'].append(test_mape)
        
        print(f"  Val  - MSE: {val_mse:.4f}, MAPE: {val_mape:.4f}, MAE: {val_mae:.4f}")
        print(f"  Test - MSE: {test_mse:.4f}, MAPE: {test_mape:.4f}, MAE: {test_mae:.4f}")
        
        # Track best model based on VALIDATION performance (but save test results too)
        current_val_score = (val_mse + val_mape + val_mae) / 3
        if current_val_score < best_score:
            best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_score = current_val_score
            best_test_results = {'mse': test_mse, 'mape': test_mape, 'mae': test_mae}
            print(f"  >>> New best model! (Val Score: {current_val_score:.4f})")
    
    # Print final results
    print("\n" + "="*60)
    print("CROSS-VALIDATION RESULTS")
    print("="*60)
    print("Validation Performance:")
    print(f"  MAE: {np.mean(evalu['val_mae']):.4f} ± {np.std(evalu['val_mae']):.4f}")
    print(f"  MSE: {np.mean(evalu['val_mse']):.4f} ± {np.std(evalu['val_mse']):.4f}")
    print(f"  MAPE: {np.mean(evalu['val_mape']):.4f} ± {np.std(evalu['val_mape']):.4f}")
    print("\nTest Performance:")
    print(f"  MAE: {np.mean(evalu['test_mae']):.4f} ± {np.std(evalu['test_mae']):.4f}")
    print(f"  MSE: {np.mean(evalu['test_mse']):.4f} ± {np.std(evalu['test_mse']):.4f}")
    print(f"  MAPE: {np.mean(evalu['test_mape']):.4f} ± {np.std(evalu['test_mape']):.4f}")
    print(f"\nBest Model Test Performance:")
    print(f"  MAE: {best_test_results['mae']:.4f}, MSE: {best_test_results['mse']:.4f}, MAPE: {best_test_results['mape']:.4f}")
        
    # Load best model for final evaluation
    clear_memory()
    final_model = social_tie_model.to(device)
    
    # Move state dict back to device
    device_state_dict = {k: v.to(device) for k, v in best_model_state.items()}
    final_model.load_state_dict(device_state_dict)
    final_model.eval()
    
    print("\n" + "="*60)
    print("IN-DOMAIN EVALUATION (Full Dataset)")
    print("="*60)
    
    # For large graphs, process in chunks if needed
    def process_large_graph(model, edge_index, edge_weight, num_nodes, chunk_size=1000):
    # def process_large_graph(model, edge_index, edge_weight, num_nodes, chunk_size=1000):
        """Process large graphs in chunks to manage memory"""
        x = torch.ones(num_nodes, 1, device=device)
        with torch.no_grad():
            # return model.predict_all_ties(x, edge_index, num_nodes)
            return vp2.inductive_social_ties(model, edge_index, edge_weight, num_nodes, node_features=x)
    
    
    edge_weight_full = (torch.ones(data.edge_index.size(1), device=device) 
                        if data.edge_attr is None 
                        else move_to_device_safely(data.edge_attr, device))
    print(edge_weight_full)
    
    clear_memory()
    T_pred = process_large_graph(final_model, 
                                move_to_device_safely(data.edge_index, device), 
                                edge_weight_full, 
                                data.num_nodes)
   
    
    # clear_memory()
    T_truth = vp2.compute_social_ties_fast_approximation(
        move_to_device_safely(data.edge_index, device), 
        edge_weight_full, 
        data.num_nodes, 
        max_hops=max_hops
    )
    
    
    # Calculate metrics for full dataset
    mse_full = torch.mean((T_pred.to(device) - T_truth.to(device)) ** 2).item()
    mae_full = torch.mean(torch.abs(T_pred.to(device) - T_truth.to(device))).item()
    mape_full = torch.mean(torch.abs((T_pred.to(device) - T_truth.to(device)) / (T_truth.to(device) + 1e-8))).item()
    
    print(f"Full dataset - MSE: {mse_full:.4f}, MAE: {mae_full:.4f}, MAPE: {mape_full:.4f}")
    
    # Save visualization for in-domain evaluation (move to CPU for plotting)
    in_domain_path = path_to_save.replace('.pdf', '_in_domain.pdf')
    plot_social_ties(T_truth.cpu(), T_pred.cpu(), in_domain_path)
    print(f"In-domain visualization saved to: {in_domain_path}")
    
    # Zero-shot evaluation on multiple unseen datasets
    if unseen_data is not None:
        print("\n" + "="*60)
        print("ZERO-SHOT EVALUATION (Multiple Unseen Datasets)")
        print("="*60)
        
        # Handle both single dataset and list of datasets
        if not isinstance(unseen_data, list):
            unseen_data = [unseen_data]
        
        print(f"Number of unseen datasets: {len(unseen_data)}")
        
        zero_shot_results = []
        all_zero_shot_metrics = {'mse': [], 'mae': [], 'mape': []}
        
        for dataset_idx, dataset in enumerate(unseen_data):
            print(f"\n--- Evaluating on Unseen Dataset {dataset_idx + 1}/{len(unseen_data)} ---")
            print(f"Dataset {dataset_idx + 1}: {dataset.num_nodes} nodes, {dataset.edge_index.size(1)} edges")
            
            # Clear memory before each dataset evaluation
            clear_memory()
            
            # Prepare unseen data
            edge_weight_unseen = (torch.ones(dataset.edge_index.size(1), device=device) 
                                  if dataset.edge_attr is None 
                                  else move_to_device_safely(dataset.edge_attr, device))
            
            # Predict social ties on unseen data
            print(f"  Predicting social ties...")
            T_pred_unseen = process_large_graph(final_model, 
                                                move_to_device_safely(dataset.edge_index, device), 
                                                edge_weight_unseen, 
                                                dataset.num_nodes)
            
            # node_pair_unseen = [(u,v) for u,v in zip(dataset.edge_index[0].tolist(), dataset.edge_index[1].tolist())]
            # node_pair_unseen = [(u,v) for u,v in combinations(range(dataset.num_nodes),2)]
            clear_memory()
            
            # Compute ground truth for unseen data
            print(f"  Computing ground truth...")
            T_truth_unseen = vp2.compute_social_ties_fast_approximation(
                move_to_device_safely(dataset.edge_index, device), 
                edge_weight_unseen, 
                dataset.num_nodes, 
                max_hops=max_hops
            )
            # T_truth_unseen = vp2.compute_social_ties_parallel(
            #     move_to_device_safely(dataset.edge_index, device), 
            #     edge_weight_unseen, 
            #     node_pair_unseen, 
            #     dataset.num_nodes
            #     )
            
            print(T_pred_unseen)
            print(T_truth_unseen)
            # Calculate zero-shot metrics for this dataset
            mse_zero = torch.mean((T_pred_unseen.to(device) - T_truth_unseen.to(device)) ** 2).item()
            mae_zero = torch.mean(torch.abs(T_pred_unseen.to(device) - T_truth_unseen.to(device))).item()
            mape_zero = torch.mean(torch.abs((T_pred_unseen.to(device) - T_truth_unseen.to(device)) / (T_truth_unseen.to(device) + 1e-8))).item()
            
            print(f"  Dataset {dataset_idx + 1} Results:")
            print(f"    MSE: {mse_zero:.4f}, MAE: {mae_zero:.4f}, MAPE: {mape_zero:.4f}")
            
            # Store results for this dataset
            dataset_results = {
                'dataset_idx': dataset_idx + 1,
                'num_nodes': dataset.num_nodes,
                'num_edges': dataset.edge_index.size(1),
                'mse': mse_zero,
                'mae': mae_zero,
                'mape': mape_zero
            }
            zero_shot_results.append(dataset_results)
            
            # Add to aggregate metrics
            all_zero_shot_metrics['mse'].append(mse_zero)
            all_zero_shot_metrics['mae'].append(mae_zero)
            all_zero_shot_metrics['mape'].append(mape_zero)
            
            # Compare performance degradation for this dataset
            print(f"  Performance degradation vs in-domain:")
            print(f"    MSE: {((mse_zero - mse_full) / mse_full * 100):+.1f}%")
            print(f"    MAE: {((mae_zero - mae_full) / mae_full * 100):+.1f}%") 
            print(f"    MAPE: {((mape_zero - mape_full) / mape_full * 100):+.1f}%")
            
            # Save zero-shot visualization for this dataset (move to CPU for plotting)
            zero_shot_path = path_to_save.replace('.pdf', f'_zero_shot_dataset_{dataset_idx + 1}.pdf')
            plot_social_ties(T_truth_unseen.cpu(), T_pred_unseen.cpu(), zero_shot_path)
            print(f"  Visualization saved to: {zero_shot_path}")
            
            # Clean up dataset-specific tensors
            del T_pred_unseen, T_truth_unseen, edge_weight_unseen
            clear_memory()
        
        print("\n" + "="*50)
        print("ZERO-SHOT EVALUATION SUMMARY")
        print("="*50)
        
        # Calculate aggregate statistics across all unseen datasets
        avg_mse = np.mean(all_zero_shot_metrics['mse'])
        avg_mae = np.mean(all_zero_shot_metrics['mae'])
        avg_mape = np.mean(all_zero_shot_metrics['mape'])
        
        std_mse = np.std(all_zero_shot_metrics['mse'])
        std_mae = np.std(all_zero_shot_metrics['mae'])
        std_mape = np.std(all_zero_shot_metrics['mape'])
        
        print(f"Average across {len(unseen_data)} datasets:")
        print(f"  MSE: {avg_mse:.4f} ± {std_mse:.4f}")
        print(f"  MAE: {avg_mae:.4f} ± {std_mae:.4f}")
        print(f"  MAPE: {avg_mape:.4f} ± {std_mape:.4f}")
        
        print(f"\nOverall performance degradation vs in-domain:")
        print(f"  MSE: {((avg_mse - mse_full) / mse_full * 100):+.1f}%")
        print(f"  MAE: {((avg_mae - mae_full) / mae_full * 100):+.1f}%") 
        print(f"  MAPE: {((avg_mape - mape_full) / mape_full * 100):+.1f}%")
        
        # Find best and worst performing datasets
        best_dataset_idx = np.argmin([r['mse'] + r['mae'] + r['mape'] for r in zero_shot_results])
        worst_dataset_idx = np.argmax([r['mse'] + r['mae'] + r['mape'] for r in zero_shot_results])
        
        print(f"\nBest performing unseen dataset: Dataset {best_dataset_idx + 1}")
        print(f"  MSE: {zero_shot_results[best_dataset_idx]['mse']:.4f}")
        print(f"Worst performing unseen dataset: Dataset {worst_dataset_idx + 1}")
        print(f"  MSE: {zero_shot_results[worst_dataset_idx]['mse']:.4f}")
        
        # Final memory cleanup
        clear_memory()
        
        # Return comprehensive results
        return {
            'cross_validation': evalu,
            'in_domain': {'mse': mse_full, 'mae': mae_full, 'mape': mape_full},
            'zero_shot': {
                'individual_results': zero_shot_results,
                'aggregate': {
                    'mse': {'mean': avg_mse, 'std': std_mse},
                    'mae': {'mean': avg_mae, 'std': std_mae},
                    'mape': {'mean': avg_mape, 'std': std_mape}
                },
                'best_dataset': best_dataset_idx + 1,
                'worst_dataset': worst_dataset_idx + 1
            },
            'best_model': final_model
        }
    else:
        print("\nNo unseen data provided. Skipping zero-shot evaluation.")
        clear_memory()
        return {
            'cross_validation': evalu,
            'in_domain': {'mse': mse_full, 'mae': mae_full, 'mape': mape_full},
            'best_model': final_model
        }






social_tie_model = vp2.GraphSAGEInductive(
    in_channels=1,
    hidden_channels=10,
    out_channels=20,
    num_layers=2
)


# social_tie_model = vp2.AsymmetricSocialTieGNN(
#       in_channels=1,  # Input feature dimension
#       hidden_channels=32,
#       out_channels=16,
#       num_layers=3,
#       use_attention=True,
#       max_path_length=3
#   )

# social_tie_model = vp4.AsymmetricSocialTieGNN(
#     in_channels=1,
#     hidden_channels=32,
#     out_channels=16,
#     num_layers=3,
#     use_attention=True
# )


# data_name = 'Karate' # Citeseer, Pubmed, Computers, Photo, Karate, ENZYMES, MUTAG, PROTEINS, NCI1
# unseen_name = ['Citeseer']
# unseen_name = ['MUTAG', 'ENZYMES', 'PROTEINS', 'NCI1', 'Citeseer', 'Cora', 'Pubmed', 'Photo', 'Computers']
# unseen_case = 'Photo'

data_name = 'Pubmed'
train_ratio=0.1 
val_ratio=0.1 
test_ratio=0.8 
n_epoch = 100

if __name__ == '__main__':
    
    print("Evaluation in a few-shot setting, test will be done on Cora, Citeseer Pubmed and Amazon datasets.")
    
    print("Loading dataset...")
    
    social = vld()
    data = social.pyg_social_net(name = data_name)
    train, val, test = social.sampling2(data, train_ratio=train_ratio, 
                                     val_ratio=val_ratio, test_ratio=test_ratio)
    # data2 = social.pyg_social_net(name = 'Citeseer')
    # data = social.pyg_social_net(name = 'Pubmed')
    # data = social.pyg_social_net(name = 'Amazon')
    # data = social.pyg_social_net(name = data_name)
    # train, val, test = social.sampling2(data, train_ratio=train_ratio, 
    #                                  val_ratio=val_ratio, test_ratio=test_ratio)
    # unseen = [
    #     social.pyg_social_net(name = name) for name in unseen_name
    #     ]
    
    eva = evaluate(
        train, 
        social_tie_model, 
        num_fold=2, 
        train_ratio=train_ratio, 
        val_ratio=val_ratio, 
        test_ratio=test_ratio,  
        n_epoch=75, 
        max_hops=5, 
        path_to_save=data_name+'.pdf', 
        unseen_data=[test],
        seed=1042
        )
    
    # data2 = social.pyg_social_net(name = unseen_case)
    _, M = vp.extract_cliques_optimized(edge_list=train.edge_index.t().tolist(), labels=train.y)
    
    st_model = eva['best_model']
    edge_weight = None
    if train.edge_attr is None:
        edge_weight = torch.ones(train.num_edges, device=device)
    T_train = vp2.compute_social_ties_fast_approximation(train.edge_index, 
                                                          edge_weight, train.num_nodes, max_hops=3)
    print(T_train)
    
    # Normalize input features
    x = F.normalize(train.x.float(), p=2, dim=1)
    # Move data to device safely
    train_edge_index = train.edge_index
    # T = vp2.inductive_social_ties(st_model, train.edge_index, edge_weight, data2.num_nodes, node_features=x)
    # print(f"Social ties matrix shape: {T.shape}")
    # print(f"Non-zero ties: {(T > 1e-6).sum().item()}")
    
    # # Initialize model
    feature_dim = train.x.shape[1]
    num_classes = M.shape[1]
    gravity_model = CGRL(in_feats=feature_dim, h_feats=[64, 32], h2_feats=[16, 8], num_class=num_classes)
       
    # # silhouette_loss_fn = SilhouetteLoss()
    
    losses, histories = gravity_model.train_model(data=train, T=T_train, M=M, epochs=50, lr=0.01, weight_decay=0.0005)
    # # model, data, T, M, epochs=150, lr=0.01, weight_decay=0.0005)
    
    
    
    edge_weight_full = None
    if test.edge_attr is None:
        edge_weight_full = torch.ones(test.num_edges, device=device)
    T_pred = vp2.inductive_social_ties(st_model, test.edge_index, 
                                       edge_weight_full, test.num_nodes, 
                                       node_features=torch.ones(test.num_nodes, 1, device=x.device))
    
    _, M_full = vp.extract_cliques_optimized(edge_list=test.edge_index.t().tolist(), labels=test.y)
    h_full, F_full, forces_g_full = gravity_model(test, T_pred, M_full)
    
    
    embedded_features = [histories[5], histories[15], histories[34]]
    title_suffix = ['Epoch 6', 'Epoch 16', 'Epoch 35' ]
    plot_node_features(train.x, embedded_features, 
                        labels=train.y, method='umap', 
                        title_suffix=title_suffix, save_path=data_name+'_training_process.pdf'
                        )
    plot_node_features(test.x, [h_full], 
                        labels=test.y, method='umap', 
                        title_suffix=['Predicted'], save_path=data_name+"_testing_process.pdf"
                        )
    
    
    res = label_classification(histories[-1], h_full, train.y, test.y)
    print(res)
    print("\n\n\n -- Comparative studies \n ")
    print("=="*60)
    
    # sage_encoder = vp2.GraphSAGEInductive(
    #     in_channels=train.x.shape[1],
    #     hidden_channels=10,
    #     out_channels=20,
    #     num_layers=2
    # )
    
    
    
    # grace_model = grace.Model(encoder, 3, 3)
    # optimizer = torch.optim.Adam(
    #     grace_model.parameters(), lr=0.01, weight_decay=0.0005)
    # losses = train_grace.train(grace_model, train.x, train.edge_index, optimizer=optimizer)
    # # Forward pass
    # gravity_model.eval()
    # h, F, forces_g = gravity_model(data2, T, M)
    # print(h.shape)
    # print(forces_g.shape)
    
    # print('='*60)
    # depart, arrive = [data2.x, histories[10], histories[15]], [histories[10], histories[15], histories[20]]
    # input_embed = data2.x
    
   
        
    
    
    
    
    
    
    