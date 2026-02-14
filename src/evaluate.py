import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.dataset import get_cifar10_loaders, get_cifar_c_loader
from src.model import get_resnet18
from src.utils import set_seed, get_device, CORRUPTIONS
from src.conformal import get_logits_and_targets, split_conformal_prediction, adaptive_prediction_sets, regularized_aps, mondrian_conformal_prediction
from src.calibration import ModelWithTemperature

def evaluate_coverage_size(prediction_sets, targets):
    """
    Calculate coverage and mean set size.
    """
    # Coverage: proportion of times true label is in the set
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
    
    # Load Model
    model = get_resnet18(num_classes=10, pretrained=False, device=device)
    model_path = os.path.join(args.checkpoint_dir, 'resnet18_cifar10_scaled.pth')
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please run train.py first.")
        return

    # Load state dict (handle ModelWithTemperature wrapper)
    state_dict = torch.load(model_path, map_location=device)
    # If the saved model was ModelWithTemperature, we need to wrap our model or extract keys
    # The train.py saves the whole ModelWithTemperature state_dict
    
    # Re-create the wrapper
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
    print("\n--- E1 & E2: CIFAR-10 Baselines ---")
    for alpha in alphas:
        print(f"\nAlpha: {alpha}")
        
        # SCP (MSP)
        sets_msp, q_msp = split_conformal_prediction(cal_logits, cal_targets, test_logits, alpha, score_type='msp')
        cov_msp, size_msp = evaluate_coverage_size(sets_msp, test_targets)
        print(f"SCP-MSP: Coverage={cov_msp:.4f}, Size={size_msp:.4f}")
        
        # APS
        sets_aps, q_aps = adaptive_prediction_sets(cal_logits, cal_targets, test_logits, alpha)
        cov_aps, size_aps = evaluate_coverage_size(sets_aps, test_targets)
        print(f"APS:     Coverage={cov_aps:.4f}, Size={size_aps:.4f}")
        
        # RAPS
        sets_raps, q_raps = regularized_aps(cal_logits, cal_targets, test_logits, alpha)
        cov_raps, size_raps = evaluate_coverage_size(sets_raps, test_targets)
        print(f"RAPS:    Coverage={cov_raps:.4f}, Size={size_raps:.4f}")
        
        results[f'cifar10_alpha_{alpha}'] = {
            'msp': (cov_msp, size_msp),
            'aps': (cov_aps, size_aps),
            'raps': (cov_raps, size_raps)
        }

    # --- E3: Distribution Shift (CIFAR-C) ---
    print("\n--- E3: Distribution Shift (CIFAR-C) ---")
    alpha = 0.1
    cifar_c_results = {'severities': [], 'msp': [], 'aps': [], 'raps': []}
    
    # We'll use one corruption for demonstration if all are not available or too slow
    # Or loop through a few
    target_corruptions = ['gaussian_noise', 'frost', 'pixelate'] # Subset for quick check
    
    # Check if CIFAR-C exists
    cifar_c_path = os.path.join(args.data_dir, 'CIFAR-10-C')
    if not os.path.exists(cifar_c_path):
        print("CIFAR-C data not found. Skipping E3.")
    else:
        for corruption in target_corruptions:
            print(f"\nCorruption: {corruption}")
            for severity in range(1, 6):
                try:
                    c_loader = get_cifar_c_loader(args.data_dir, corruption, severity, batch_size=args.batch_size)
                    c_logits, c_targets = get_logits_and_targets(scaled_model, c_loader, device)
                    
                    # Use the SAME q_hat from CIFAR-10 calibration!
                    # We need to re-compute q_hat or pass it.
                    # Let's re-compute for alpha=0.1
                    
                    # SCP-MSP
                    sets_msp, _ = split_conformal_prediction(cal_logits, cal_targets, c_logits, alpha, score_type='msp')
                    cov_msp, size_msp = evaluate_coverage_size(sets_msp, c_targets)
                    
                    # APS
                    sets_aps, _ = adaptive_prediction_sets(cal_logits, cal_targets, c_logits, alpha)
                    cov_aps, size_aps = evaluate_coverage_size(sets_aps, c_targets)
                    
                    # RAPS
                    sets_raps, _ = regularized_aps(cal_logits, cal_targets, c_logits, alpha)
                    cov_raps, size_raps = evaluate_coverage_size(sets_raps, c_targets)
                    
                    print(f"Sev {severity}: MSP Cov={cov_msp:.3f}, APS Cov={cov_aps:.3f}, RAPS Cov={cov_raps:.3f}")
                    
                    cifar_c_results['severities'].append(severity)
                    cifar_c_results['msp'].append(cov_msp)
                    cifar_c_results['aps'].append(cov_aps)
                    cifar_c_results['raps'].append(cov_raps)
                    
                except Exception as e:
                    print(f"Skipping {corruption} severity {severity}: {e}")

    # --- E5: Mondrian CP ---
    print("\n--- E5: Mondrian CP (Class-Conditional) ---")
    sets_mondrian, q_mondrian = mondrian_conformal_prediction(cal_logits, cal_targets, test_logits, alpha, score_type='msp')
    cov_mondrian, size_mondrian = evaluate_coverage_size(sets_mondrian, test_targets)
    print(f"Mondrian (MSP): Coverage={cov_mondrian:.4f}, Size={size_mondrian:.4f}")
    
    # Check per-class coverage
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
    print("\n--- Generating Risk-Coverage Curves ---")
    alphas_curve = np.linspace(0.01, 0.5, 20)
    risk_cov_results = {'alphas': alphas_curve, 'msp': [], 'aps': [], 'raps': []}
    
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
        
    results['risk_coverage'] = risk_cov_results

    # --- E4: Shifted Re-calibration ---
    print("\n--- E4: Shifted Re-calibration ---")
    
    # We will use 'gaussian_noise' severity 5 as the target shift for demonstration
    target_corruption = 'gaussian_noise'
    target_severity = 5
    m_values = [50, 100, 500]
    
    if os.path.exists(cifar_c_path):
        try:
            print(f"Target Shift: {target_corruption} s={target_severity}")
            # Load full shifted dataset
            loader = get_cifar_c_loader(args.data_dir, target_corruption, target_severity, batch_size=args.batch_size)
            logits, targets = get_logits_and_targets(scaled_model, loader, device)
            
            n_total = logits.size(0)
            indices = torch.randperm(n_total)
            
            results['recalibration'] = {}
            
            for m in m_values:
                print(f"\nRe-calibrating with m={m} samples...")
                
                # Split into calibration (m) and test (rest)
                cal_idx = indices[:m]
                test_idx = indices[m:]
                
                shift_cal_logits = logits[cal_idx]
                shift_cal_targets = targets[cal_idx]
                
                shift_test_logits = logits[test_idx]
                shift_test_targets = targets[test_idx]
                
                # Re-calibrate SCP (MSP)
                # We calculate q_hat on the *shifted* calibration set
                sets_msp, q_new = split_conformal_prediction(shift_cal_logits, shift_cal_targets, shift_test_logits, alpha, score_type='msp')
                cov_msp, size_msp = evaluate_coverage_size(sets_msp, shift_test_targets)
                
                print(f"m={m}: Coverage={cov_msp:.4f}, Size={size_msp:.4f}, q_hat={q_new:.4f}")
                results['recalibration'][m] = (cov_msp, size_msp)
                
        except Exception as e:
            print(f"Error in E4: {e}")
    else:
        print("CIFAR-C not found. Skipping E4.")

    # Save results
    np.save(os.path.join(args.checkpoint_dir, 'results.npy'), results)
    print("Results saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate Conformal Prediction')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    run_experiments(args)
