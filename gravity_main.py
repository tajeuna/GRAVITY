#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan 16 18:23:54 2026

@author: tajeet01
"""




import torch
from datahandler import load_data as ld
from datahandler import SamplingSuite as ss
# from gravity_log_space_social_tie import (
#     DataSplit,
#     run_social_tie_experiment,
#     get_device,
#     set_seed
# )
from gravity_log_space_social_tie_4 import (
    DataSplit,
    run_social_tie_experiment,
    get_device,
    set_seed
)
import argparse
import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

def main():
    parser = argparse.ArgumentParser(description="Social Tie GNN Experiment")
    
    # Dataset arguments
    parser.add_argument("--dataset", type=str, default="Computers",
                       choices=["Karate", "Cora", "Citeseer", "Pubmed",
                                "Computers", "Photo", "MUTAG", "ENZYMES",
                                "PROTEINS", "COLLAB", "IMDB-BINARY",
                                "REDDIT-BINARY", "NCI1"],
                       help="Dataset name")
    
    parser.add_argument("--tu_index", type=int, default=0,
                       help="Index for TU dataset graphs (default: 0)")
    
    # Sampling arguments
    parser.add_argument("--train_ratio", type=float, default=0.7,
                       help="Training set ratio")
    parser.add_argument("--val_ratio", type=float, default=0.15,
                       help="Validation set ratio")
    parser.add_argument("--test_ratio", type=float, default=0.15,
                       help="Test set ratio")
    parser.add_argument("--mode", type=str, default="progressive",
                       choices=["progressive", "disjoint"],
                       help="Inductive sampling strategy")
    
    # Model arguments
    parser.add_argument("--ground_truth_method", type=str, default="spectral",
                       choices=["exact", "spectral", "random_walk", "sparse", "auto"],
                       help="Method for computing ground truth social ties")
    parser.add_argument("--max_hops", type=int, default=6,
                       help="Maximum propagation hops")
    parser.add_argument("--hidden_dim", type=int, default=64,
                       help="Hidden dimension for GNN")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=100,
                       help="Training epochs")
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size")
    
    # Experimental arguments
    parser.add_argument("--seed", type=int, default=1024,
                       help="Random seed")
    parser.add_argument("--output_dir", type=str, default="results",
                       help="Output directory for results")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda, mps, cpu, or auto)")
    parser.add_argument("--verbose", action="store_true",
                       help="Print detailed progress information")
    
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Set device
    if args.device is None:
        device = get_device()
    elif args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    elif args.device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"SOCIAL TIE GNN EXPERIMENT")
    print(f"{'='*70}")
    print(f"Dataset: {args.dataset}")
    print(f"Device: {device}")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*70}\n")
    
    # 1. Load dataset
    print("Loading dataset...")
    loader = ld()
    
    try:
        if args.dataset in ["MUTAG", "ENZYMES", "PROTEINS", "COLLAB", 
                           "IMDB-BINARY", "REDDIT-BINARY", "NCI1"]:
            data = loader.pyg_social_net(name=args.dataset, tu_index=args.tu_index)
        else:
            data = loader.pyg_social_net(name=args.dataset)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nAvailable datasets:")
        print(loader.get_available_datasets())
        return
    
    print(f"Loaded graph: {data.num_nodes} nodes, {data.num_edges} edges")
    
    # 2. Split data
    print("\nSplitting data...")
    train, val, test = ss.inductive(
        data=data,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        mode=args.mode
    )
    
    print(f"Train graph: {train.num_nodes} nodes, {train.num_edges} edges")
    print(f"Val graph: {val.num_nodes} nodes, {val.num_edges} edges")
    print(f"Test graph: {test.num_nodes} nodes, {test.num_edges} edges")
    
    # Create DataSplit object
    data_split = DataSplit(train=train, val=val, test=test)
    
    # 3. Run experiment
    print(f"\nStarting experiment...")
    
    results = run_social_tie_experiment(
        data_split=data_split,
        ground_truth_method=args.ground_truth_method,
        max_hops=args.max_hops,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
        output_dir=args.output_dir,
        verbose=args.verbose
    )
    
    # 4. Print summary
    print(f"\n{'='*70}")
    print(f"EXPERIMENT SUMMARY")
    print(f"{'='*70}")
    
    test_metrics = results['metrics']['test']
    print(f"\nTest Set Performance:")
    print(f"  Original Space - MSE: {test_metrics['mse']:.6f}, MAE: {test_metrics['mae']:.6f}")
    print(f"  Log Space - MSE: {test_metrics['mse_log']:.6f}, MAE: {test_metrics['mae_log']:.6f}")
    print(f"  Correlations - Pearson: {test_metrics['pearson']:.4f}, Spearman: {test_metrics['spearman']:.4f}")
    
    print(f"\nResults saved to: {args.output_dir}/")
    print(f"{'='*70}\n")
    
    return results

if __name__ == "__main__":
    main()





    
    
    
   
    
    