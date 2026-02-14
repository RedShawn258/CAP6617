import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.dataset import get_cifar10_loaders, get_cifar_c_loader
from src.model import get_model
from src.utils import set_seed, get_device, CORRUPTIONS
from src.conformal import (get_logits_and_targets, split_conformal_prediction, 
                            adaptive_prediction_sets, regularized_aps, 
                            mondrian_conformal_prediction, hybrid_mondrian_raps, predict_with_tta)
from src.calibration import ModelWithTemperature

def evaluate_coverage_size(prediction_sets, targets):
    """
    Calculate coverage and mean set size.
    """
    #coverage: proportion of times true label is in the set
    # prediction_sets is (N, K) bool
    # targets is (N)
    
    # Gather the value at the target index
    n = targets.size(0)
    covered = prediction_sets[torch.arange(n, device=prediction_sets.device), targets]
    coverage = covered.float().mean().item()
    
    # Set size
    set_sizes = prediction_sets.float().sum(dim=1)
    mean_size = set_sizes.mean().item()
    
    return coverage, mean_size

def run_experiments(args):
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")
    
    # Load Data
    _, val_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load Model (with temperature scaling)
    model = get_model(arch=args.arch, num_classes=10, pretrained=False, device=device)
    model_path = os.path.join(args.checkpoint_dir, f'{args.arch}_cifar10_scaled.pth')
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train.py first.")
        return

    # Load state dict (handle ModelWithTemperature wrapper)
    state_dict = torch.load(model_path, map_location=device)
    scaled_model = ModelWithTemperature(model, device)
    scaled_model.load_state_dict(state_dict)
    scaled_model.eval()
    
    print(f"Model loaded. Temperature: {scaled_model.temperature.item():.4f}")
    
    # Get logits for calibration and test sets
    print("Getting logits for CIFAR-10...")
    cal_logits, cal_targets = get_logits_and_targets(scaled_model, val_loader, device)
    test_logits, test_targets = get_logits_and_targets(scaled_model, test_loader, device)
    
    alphas = [0.05, 0.1]
    results = {}
    
    # --- E1 & E2: CIFAR-10 Baselines ---
    print("\n" + "="*60)
    print("E1 & E2: CIFAR-10 Baselines")
    print("="*60)
    
    for alpha in alphas:
        print(f"\nAlpha: {alpha}")
        
        # SCP (MSP)
        sets_msp, q_msp = split_conformal_prediction(cal_logits, cal_targets, test_logits, alpha, score_type='msp')
        cov_msp, size_msp = evaluate_coverage_size(sets_msp, test_targets)
        print(f"SCP-MSP:  Coverage={cov_msp:.4f}, Size={size_msp:.4f}")
        
        # APS
        sets_aps, q_aps = adaptive_prediction_sets(cal_logits, cal_targets, test_logits, alpha)
        cov_aps, size_aps = evaluate_coverage_size(sets_aps, test_targets)
        print(f"APS:      Coverage={cov_aps:.4f}, Size={size_aps:.4f}")
        
        # RAPS
        sets_raps, q_raps = regularized_aps(cal_logits, cal_targets, test_logits, alpha)
        cov_raps, size_raps = evaluate_coverage_size(sets_raps, test_targets)
        print(f"RAPS:     Coverage={cov_raps:.4f}, Size={size_raps:.4f}")
        
        # Hybrid Mondrian-RAPS
        sets_hybrid, q_hybrid = hybrid_mondrian_raps(cal_logits, cal_targets, test_logits, alpha)
        cov_hybrid, size_hybrid = evaluate_coverage_size(sets_hybrid, test_targets)
        print(f"HYBRID:   Coverage={cov_hybrid:.4f}, Size={size_hybrid:.4f}")
        
        results[f'cifar10_alpha_{alpha}'] = {
            'msp': (cov_msp, size_msp),
            'aps': (cov_aps, size_aps),
            'raps': (cov_raps, size_raps),
            'hybrid': (cov_hybrid, size_hybrid)
        }

    # --- Temperature Ablation (E2b) ---
    if args.temp_ablation:
        print("\n" + "="*60)
        print("E2b: Temperature Scaling Ablation")
        print("="*60)
        
        # Load model WITHOUT temperature scaling
        model_no_temp = get_model(arch=args.arch, num_classes=10, pretrained=False, device=device)
        model_path_no_temp = os.path.join(args.checkpoint_dir, f'{args.arch}_cifar10.pth')
        
        if os.path.exists(model_path_no_temp):
            model_no_temp.load_state_dict(torch.load(model_path_no_temp, map_location=device))
            model_no_temp.eval()
            
            # Get logits without temperature
            cal_logits_no_temp, _ = get_logits_and_targets(model_no_temp, val_loader, device)
            test_logits_no_temp, _ = get_logits_and_targets(model_no_temp, test_loader, device)
            
            alpha = 0.1
            print(f"\nComparison at alpha={alpha}:")
            print("\nWith Temperature Scaling (T={:.3f}):".format(scaled_model.temperature.item()))
            
            # With temperature
            sets_aps_temp, _ = adaptive_prediction_sets(cal_logits, cal_targets, test_logits, alpha)
            cov_temp, size_temp = evaluate_coverage_size(sets_aps_temp, test_targets)
            print(f"  APS: Coverage={cov_temp:.4f}, Size={size_temp:.4f}")
            
            print("\nWithout Temperature Scaling (T=1.0):")
            
            # Without temperature
            sets_aps_no_temp, _ = adaptive_prediction_sets(cal_logits_no_temp, cal_targets, test_logits_no_temp, alpha)
            cov_no_temp, size_no_temp = evaluate_coverage_size(sets_aps_no_temp, test_targets)
            print(f"  APS: Coverage={cov_no_temp:.4f}, Size={size_no_temp:.4f}")
            
            print(f"\nImprovement: Coverage Δ={cov_temp-cov_no_temp:.4f}, Size Δ={size_temp-size_no_temp:.4f}")
            
            results['temp_ablation'] = {
                'with_temp': (cov_temp, size_temp),
                'without_temp': (cov_no_temp, size_no_temp)
            }
        else:
            print("Model without temperature not found. Skipping ablation.")

    # --- E3: Distribution Shift (CIFAR-C) ---
    print("\n" + "="*60)
    print("E3: Distribution Shift (CIFAR-C)")
    print("="*60)
    
    alpha = 0.1
    
    # Check if CIFAR-C exists
    cifar_c_path = os.path.join(args.data_dir, 'CIFAR-10-C')
    if not os.path.exists(cifar_c_path):
        print("CIFAR-C data not found. Skipping E3.")
    else:
        # Run ALL 15 corruptions
        cifar_c_full_results = {}
        
        for corruption in CORRUPTIONS:
            print(f"\nCorruption: {corruption}")
            corruption_results = {'severities': [], 'msp': [], 'aps': [], 'raps': [], 'hybrid': []}
            
            for severity in range(1, 6):
                try:
                    c_loader = get_cifar_c_loader(args.data_dir, corruption, severity, batch_size=args.batch_size)
                    c_logits, c_targets = get_logits_and_targets(scaled_model, c_loader, device)
                    
                    # SCP-MSP
                    sets_msp, _ = split_conformal_prediction(cal_logits, cal_targets, c_logits, alpha, score_type='msp')
                    cov_msp, size_msp = evaluate_coverage_size(sets_msp, c_targets)
                    
                    # APS
                    sets_aps, _ = adaptive_prediction_sets(cal_logits, cal_targets, c_logits, alpha)
                    cov_aps, size_aps = evaluate_coverage_size(sets_aps, c_targets)
                    
                    # RAPS
                    sets_raps, _ = regularized_aps(cal_logits, cal_targets, c_logits, alpha)
                    cov_raps, size_raps = evaluate_coverage_size(sets_raps, c_targets)
                    
                    # Hybrid
                    sets_hybrid, _ = hybrid_mondrian_raps(cal_logits, cal_targets, c_logits, alpha)
                    cov_hybrid, size_hybrid = evaluate_coverage_size(sets_hybrid, c_targets)
                    
                    print(f"  Sev {severity}: MSP={cov_msp:.3f}, APS={cov_aps:.3f}, RAPS={cov_raps:.3f}, HYBRID={cov_hybrid:.3f}")
                    
                    corruption_results['severities'].append(severity)
                    corruption_results['msp'].append(cov_msp)
                    corruption_results['aps'].append(cov_aps)
                    corruption_results['raps'].append(cov_raps)
                    corruption_results['hybrid'].append(cov_hybrid)
                    
                except Exception as e:
                    print(f"  Skipping severity {severity}: {e}")
            
            cifar_c_full_results[corruption] = corruption_results
        
        results['cifar_c'] = cifar_c_full_results

    # --- E4: Shifted Re-calibration ---
    print("\n" + "="*60)
    print("E4: Shifted Re-calibration")
    print("="*60)
    
    target_corruption = 'gaussian_noise'
    target_severity = 5
    m_values = [50, 100, 500]
    
    if os.path.exists(cifar_c_path):
        try:
            print(f"Target Shift: {target_corruption} severity={target_severity}")
            loader = get_cifar_c_loader(args.data_dir, target_corruption, target_severity, batch_size=args.batch_size)
            logits, targets = get_logits_and_targets(scaled_model, loader, device)
            
            n_total = logits.size(0)
            indices = torch.randperm(n_total)
            
            results['recalibration'] = {}
            
            for m in m_values:
                print(f"\nRe-calibrating with m={m} samples...")
                
                cal_idx = indices[:m]
                test_idx = indices[m:]
                
                shift_cal_logits = logits[cal_idx]
                shift_cal_targets = targets[cal_idx]
                shift_test_logits = logits[test_idx]
                shift_test_targets = targets[test_idx]
                
                # SCP
                sets_msp, q_new = split_conformal_prediction(shift_cal_logits, shift_cal_targets, shift_test_logits, alpha, score_type='msp')
                cov_msp, size_msp = evaluate_coverage_size(sets_msp, shift_test_targets)
                
                print(f"  m={m}: Coverage={cov_msp:.4f}, Size={size_msp:.4f}")
                results['recalibration'][m] = (cov_msp, size_msp)
                
        except Exception as e:
            print(f"Error in E4: {e}")
    else:
        print("CIFAR-C not found. Skipping E4.")

    # --- E5: Mondrian CP ---
    print("\n" + "="*60)
    print("E5: Mondrian CP (Class-Conditional)")
    print("="*60)
    
    alpha = 0.1
    sets_mondrian, q_mondrian = mondrian_conformal_prediction(cal_logits, cal_targets, test_logits, alpha, score_type='msp')
    cov_mondrian, size_mondrian = evaluate_coverage_size(sets_mondrian, test_targets)
    print(f"Mondrian (MSP): Coverage={cov_mondrian:.4f}, Size={size_mondrian:.4f}")
    
    # Per-class coverage
    class_coverages = []
    for k in range(10):
        idx_k = (test_targets == k)
        if idx_k.sum() > 0:
            cov_k = sets_mondrian[idx_k, k].float().mean().item()
            class_coverages.append(cov_k)
    print(f"Per-class coverage range: {min(class_coverages):.4f} - {max(class_coverages):.4f}")
    
    results['mondrian'] = {
        'global': (cov_mondrian, size_mondrian),
        'per_class': class_coverages
    }

    # --- Risk-Coverage Curves ---
    print("\n" + "="*60)
    print("Generating Risk-Coverage Curves")
    print("="*60)
    
    alphas_curve = np.linspace(0.01, 0.5, 20)
    risk_cov_results = {'alphas': alphas_curve, 'msp': [], 'aps': [], 'raps': [], 'hybrid': []}
    
    for a in tqdm(alphas_curve, desc="Risk-Coverage"):
        # MSP
        s_msp, _ = split_conformal_prediction(cal_logits, cal_targets, test_logits, a, score_type='msp')
        c_msp, sz_msp = evaluate_coverage_size(s_msp, test_targets)
        risk_cov_results['msp'].append((c_msp, sz_msp))
        
        # APS
        s_aps, _ = adaptive_prediction_sets(cal_logits, cal_targets, test_logits, a)
        c_aps, sz_aps = evaluate_coverage_size(s_aps, test_targets)
        risk_cov_results['aps'].append((c_aps, sz_aps))
        
        # RAPS
        s_raps, _ = regularized_aps(cal_logits, cal_targets, test_logits, a)
        c_raps, sz_raps = evaluate_coverage_size(s_raps, test_targets)
        risk_cov_results['raps'].append((c_raps, sz_raps))
        
        # Hybrid
        s_hybrid, _ = hybrid_mondrian_raps(cal_logits, cal_targets, test_logits, a)
        c_hybrid, sz_hybrid = evaluate_coverage_size(s_hybrid, test_targets)
        risk_cov_results['hybrid'].append((c_hybrid, sz_hybrid))
        
    results['risk_coverage'] = risk_cov_results

    # --- E6: Test-Time Augmentation (TTA) ---
    print("\n" + "="*60)
    print("E6: Test-Time Augmentation (TTA) Robustness")
    print("="*60)
    
    if os.path.exists(cifar_c_path):
        try:
            # Use Gaussian Noise Sev 5 as the test case
            loader = get_cifar_c_loader(args.data_dir, 'gaussian_noise', 5, batch_size=args.batch_size)
            
            # Standard (already computed in E3, but re-computing for clarity)
            print("Standard Prediction (No TTA):")
            logits_std, targets_std = get_logits_and_targets(scaled_model, loader, device)
            sets_std, _ = hybrid_mondrian_raps(cal_logits, cal_targets, logits_std, alpha=0.1)
            cov_std, size_std = evaluate_coverage_size(sets_std, targets_std)
            print(f"  Hybrid Coverage: {cov_std:.4f}, Size: {size_std:.4f}")
            
            # With TTA
            print("With TTA (4 augments):")
            logits_tta, targets_tta = predict_with_tta(scaled_model, loader, device, num_augments=4)
            sets_tta, _ = hybrid_mondrian_raps(cal_logits, cal_targets, logits_tta, alpha=0.1)
            cov_tta, size_tta = evaluate_coverage_size(sets_tta, targets_tta)
            print(f"  Hybrid Coverage: {cov_tta:.4f}, Size: {size_tta:.4f}")
            
            print(f"Improvement: Coverage Δ={cov_tta-cov_std:.4f}")
            
            results['tta'] = {
                'std': (cov_std, size_std),
                'tta': (cov_tta, size_tta)
            }
            
        except Exception as e:
            print(f"Error in E6: {e}")
    else:
        print("CIFAR-C not found. Skipping E6.")

    # --- E7: Coverage Diagnostics (Conditional Analysis) ---
    print("\n" + "="*60)
    print("E7: Coverage Diagnostics - Understanding Failures")
    print("="*60)
    
    # Stratified coverage analysis on CIFAR-10 test set
    alpha = 0.1
    
    # Get predictions and sets
    sets_hybrid, _ = hybrid_mondrian_raps(cal_logits, cal_targets, test_logits, alpha)
    
    # Get model predictions
    probs = torch.softmax(test_logits, dim=1)
    max_probs, predictions = probs.max(dim=1)
    correctness = (predictions == test_targets).float()
    
    # Coverage indicator
    covered = sets_hybrid[torch.arange(len(test_targets)), test_targets]
    
    print("\nConditional Coverage Analysis:")
    
    # 1. Stratify by confidence
    confidence_bins = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.95), (0.95, 1.0)]
    print("\n1. Coverage by Model Confidence:")
    confidence_stratified = []
    for low, high in confidence_bins:
        mask = (max_probs >= low) & (max_probs < high)
        if mask.sum() > 0:
            cov = covered[mask].float().mean().item()
            size = sets_hybrid[mask].float().sum(dim=1).mean().item()
            n = mask.sum().item()
            confidence_stratified.append((low, high, cov, size, n))
            print(f"  [{low:.2f}, {high:.2f}): Coverage={cov:.3f}, Size={size:.2f}, N={n}")
    
    # 2. Stratify by correctness
    print("\n2. Coverage by Model Correctness:")
    correctness_stratified = []
    for correct_val, label in [(1, "Correct"), (0, "Wrong")]:
        mask = (correctness == correct_val)
        if mask.sum() > 0:
            cov = covered[mask].float().mean().item()
            size = sets_hybrid[mask].float().sum(dim=1).mean().item()
            n = mask.sum().item()
            correctness_stratified.append((correct_val, cov, size, n))
            print(f"  {label}: Coverage={cov:.3f}, Size={size:.2f}, N={n}")
    
    # 3. Stratify by class
    print("\n3. Coverage by Class:")
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    class_stratified = []
    for k in range(10):
        mask = (test_targets == k)
        if mask.sum() > 0:
            cov = covered[mask].float().mean().item()
            size = sets_hybrid[mask].float().sum(dim=1).mean().item()
            acc = correctness[mask].mean().item()
            n = mask.sum().item()
            class_stratified.append((k, class_names[k], cov, size, acc, n))
            print(f"  {class_names[k]:12s}: Coverage={cov:.3f}, Size={size:.2f}, Acc={acc:.3f}, N={n}")
    
    # 4. Joint analysis: Confidence × Correctness
    print("\n4. Joint Analysis (Confidence × Correctness):")
    joint_stratified = []
    for correct_val, label in [(1, "Correct"), (0, "Wrong")]:
        for low, high in [(0.0, 0.9), (0.9, 1.0)]:
            mask = (correctness == correct_val) & (max_probs >= low) & (max_probs < high)
            if mask.sum() > 10:  # Only report if enough samples
                cov = covered[mask].float().mean().item()
                size = sets_hybrid[mask].float().sum(dim=1).mean().item()
                n = mask.sum().item()
                joint_stratified.append((label, low, high, cov, size, n))
                print(f"  {label}, Conf [{low:.1f}, {high:.1f}): Coverage={cov:.3f}, Size={size:.2f}, N={n}")
    
    results['diagnostics'] = {
        'confidence': confidence_stratified,
        'correctness': correctness_stratified,
        'class': class_stratified,
        'joint': joint_stratified
    }

    # Save results
    results_path = os.path.join(args.checkpoint_dir, 'results_full.npy')
    np.save(results_path, results)
    print(f"\nResults saved to {results_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Comprehensive Conformal Prediction Evaluation')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'resnet50', 'resnet101'], help='Model architecture')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--temp_ablation', action='store_true', help='Run temperature scaling ablation')
    
    args = parser.parse_args()
    run_experiments(args)
