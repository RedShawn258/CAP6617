import torch
import numpy as np

def get_logits_and_targets(model, loader, device):
    """
    Get logits and targets from a model and loader.
    """
    model.eval()
    logits_list = []
    targets_list = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            logits_list.append(logits)
            targets_list.append(targets)
    return torch.cat(logits_list), torch.cat(targets_list).to(device)

def split_conformal_prediction(cal_logits, cal_targets, test_logits, alpha=0.1, score_type='msp'):
    """
    Split Conformal Prediction (SCP).
    """
    cal_probs = torch.softmax(cal_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    
    n = cal_logits.size(0)
    
    # Calculate non-conformity scores on calibration set
    if score_type == 'msp':
        # 1 - softmax probability of true class
        cal_scores = 1.0 - cal_probs[torch.arange(n), cal_targets]
    elif score_type == 'nll':
        # - log probability of true class
        cal_scores = -torch.log(cal_probs[torch.arange(n), cal_targets] + 1e-6)
    else:
        raise ValueError(f"Unknown score type: {score_type}")
    
    # Calculate quantile
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = torch.quantile(cal_scores, q_level, interpolation='higher')
    
    # Generate prediction sets for test set
    if score_type == 'msp':
        # Include classes with 1 - prob <= q_hat  =>  prob >= 1 - q_hat
        prediction_sets = test_probs >= (1.0 - q_hat)
    elif score_type == 'nll':
        # Include classes with -log(prob) <= q_hat => prob >= exp(-q_hat)
        prediction_sets = test_probs >= torch.exp(-q_hat)
        
    return prediction_sets, q_hat

def adaptive_prediction_sets(cal_logits, cal_targets, test_logits, alpha=0.1, randomize=True):
    """
    Adaptive Prediction Sets (APS).
    """
    cal_probs = torch.softmax(cal_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    
    n = cal_logits.size(0)
    
    # Get scores for calibration set
    # Sort probabilities in descending order
    cal_probs_sorted, cal_idx_sorted = torch.sort(cal_probs, dim=1, descending=True)
    
    # Get rank of true class
    # We need to find where the true label is in the sorted indices
    # This is a bit tricky to vectorize efficiently
    
    # Cumulative sum of sorted probabilities
    cal_cum_probs = torch.cumsum(cal_probs_sorted, dim=1)
    
    # Find the index of the true label in the sorted array
    # cal_idx_sorted is (N, K), cal_targets is (N)
    # We want to find j such that cal_idx_sorted[i, j] == cal_targets[i]
    
    # Create a mask
    target_mask = cal_idx_sorted == cal_targets.unsqueeze(1) # (N, K)
    
    # Get the cumulative probability at the true label's position
    # The score E_i is the cumulative probability up to the true label
    # However, APS usually defines score as sum_{y' : p(y') > p(y_i)} p(y') + p(y_i)
    # Which is exactly what cumsum gives at the position of the true label
    
    # We need to gather the value from cumsum where target_mask is True
    # Since there is exactly one True per row, we can sum across dim 1 (or max)
    cal_scores = (cal_cum_probs * target_mask.float()).sum(dim=1)
    
    if randomize:
        # Subtract U * p_y to smooth the score
        # U ~ Uniform(0, 1)
        # score = cum_prob_prev + U * prob_true
        # But standard APS implementation often uses: score = cum_prob_true - U * prob_true
        U = torch.rand(n, device=cal_logits.device)
        # Get probability of true class
        p_true = cal_probs[torch.arange(n), cal_targets]
        cal_scores = cal_scores - U * p_true

    # Calculate quantile
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = torch.quantile(cal_scores, q_level, interpolation='higher')
    
    # Generate sets for test data
    test_probs_sorted, test_idx_sorted = torch.sort(test_probs, dim=1, descending=True)
    test_cum_probs = torch.cumsum(test_probs_sorted, dim=1)
    
    # Include classes where cumulative prob <= q_hat
    # Actually, we include the first class that exceeds q_hat as well (to be conservative)
    # Or strictly: set = {y : score(x, y) <= q_hat}
    
    # For a candidate label y, its score is cum_prob_at_y (minus randomization)
    # Since we can't easily randomize at test time for the set construction in the same way (it's a set),
    # usually we just threshold the cumulative sum.
    
    # Standard APS: include top-k classes such that sum p_i >= 1-alpha (roughly)
    # Here we use the calibrated q_hat.
    
    # We want to find k such that test_cum_probs[:, k] <= q_hat
    # But wait, if q_hat is high (e.g. 0.95), we include many classes.
    
    prediction_sets_sorted = test_cum_probs <= q_hat
    
    # We must include the first class that crosses the threshold?
    # No, the definition is usually: include y if score(y) <= q_hat.
    # score(y) is the cumulative probability up to y.
    # So if cum_prob <= q_hat, include it.
    
    # However, usually we need to include at least one class, and usually the one that *crosses* the boundary is included?
    # Let's stick to the strict definition: E_i <= Q_hat.
    
    # If randomize was used, we need to account for it?
    # "In practice, we often skip randomization at test time and just use the deterministic version or include the boundary class."
    # Let's use the deterministic inclusion: include all classes where cum_prob - p_y < q_hat?
    # Or just cum_prob <= q_hat.
    
    # Let's ensure we include at least the top-1 class.
    prediction_sets_sorted[:, 0] = True
    
    # Map back to original indices
    prediction_sets = torch.zeros_like(test_probs, dtype=torch.bool)
    prediction_sets.scatter_(1, test_idx_sorted, prediction_sets_sorted)
    
    return prediction_sets, q_hat

def regularized_aps(cal_logits, cal_targets, test_logits, alpha=0.1, k_reg=5, lambda_reg=0.2, randomize=True):
    """
    Regularized Adaptive Prediction Sets (RAPS).
    """
    cal_probs = torch.softmax(cal_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    n = cal_logits.size(0)
    
    cal_probs_sorted, cal_idx_sorted = torch.sort(cal_probs, dim=1, descending=True)
    cal_cum_probs = torch.cumsum(cal_probs_sorted, dim=1)
    
    target_mask = cal_idx_sorted == cal_targets.unsqueeze(1)
    
    # Calculate regularization term
    # L_reg(y) = lambda * max(0, rank(y) - k_reg)
    # rank is 1-based index (0, 1, 2...) -> (1, 2, 3...)
    ranks = torch.arange(1, cal_logits.size(1) + 1, device=cal_logits.device).unsqueeze(0).expand(n, -1)
    reg_term = lambda_reg * torch.clamp(ranks - k_reg, min=0)
    
    # Add regularization to cumulative probabilities
    cal_scores_all = cal_cum_probs + reg_term
    
    # Get score for true label
    cal_scores = (cal_scores_all * target_mask.float()).sum(dim=1)
    
    if randomize:
        U = torch.rand(n, device=cal_logits.device)
        p_true = cal_probs[torch.arange(n), cal_targets]
        cal_scores = cal_scores - U * p_true

    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = torch.quantile(cal_scores, q_level, interpolation='higher')
    
    # Test sets
    test_probs_sorted, test_idx_sorted = torch.sort(test_probs, dim=1, descending=True)
    test_cum_probs = torch.cumsum(test_probs_sorted, dim=1)
    
    # Create ranks for test set
    n_test = test_logits.size(0)
    test_ranks = torch.arange(1, test_logits.size(1) + 1, device=test_logits.device).unsqueeze(0).expand(n_test, -1)
    test_reg_term = lambda_reg * torch.clamp(test_ranks - k_reg, min=0)
    test_scores_all = test_cum_probs + test_reg_term
    
    prediction_sets_sorted = test_scores_all <= q_hat
    prediction_sets_sorted[:, 0] = True # Always include top-1
    
    prediction_sets = torch.zeros_like(test_probs, dtype=torch.bool)
    prediction_sets.scatter_(1, test_idx_sorted, prediction_sets_sorted)
    
    return prediction_sets, q_hat

def mondrian_conformal_prediction(cal_logits, cal_targets, test_logits, alpha=0.1, score_type='msp'):
    """
    Mondrian (Class-Conditional) Conformal Prediction.
    Computes a separate quantile for each class.
    """
    cal_probs = torch.softmax(cal_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    n = cal_logits.size(0)
    num_classes = cal_logits.size(1)
    
    # Calculate scores
    if score_type == 'msp':
        cal_scores = 1.0 - cal_probs[torch.arange(n), cal_targets]
    elif score_type == 'nll':
        cal_scores = -torch.log(cal_probs[torch.arange(n), cal_targets] + 1e-6)
    
    # Compute quantiles per class
    q_hats = torch.zeros(num_classes, device=cal_logits.device)
    
    for k in range(num_classes):
        # Get scores for calibration examples of class k
        idx_k = (cal_targets == k)
        scores_k = cal_scores[idx_k]
        
        n_k = scores_k.size(0)
        if n_k == 0:
            q_hats[k] = 1.0 # Conservative fallback
            continue
            
        q_level = np.ceil((n_k + 1) * (1 - alpha)) / n_k
        # Clamp to 1.0 max
        q_level = min(q_level, 1.0)
        
        q_hats[k] = torch.quantile(scores_k, q_level, interpolation='higher')
        
    # Generate prediction sets
    # For each test example, we check if score(x, k) <= q_hat_k for all k
    # score(x, k) = 1 - p_k (for MSP)
    
    prediction_sets = torch.zeros_like(test_probs, dtype=torch.bool)
    
    if score_type == 'msp':
        # 1 - p_k <= q_hat_k  =>  p_k >= 1 - q_hat_k
        # We need to broadcast q_hats to (N, K)
        q_hats_expanded = q_hats.unsqueeze(0).expand(test_probs.size(0), -1)
        prediction_sets = test_probs >= (1.0 - q_hats_expanded)
        
    elif score_type == 'nll':
        # -log(p_k) <= q_hat_k => p_k >= exp(-q_hat_k)
        q_hats_expanded = q_hats.unsqueeze(0).expand(test_probs.size(0), -1)
        prediction_sets = test_probs >= torch.exp(-q_hats_expanded)
        
    return prediction_sets, q_hats

def hybrid_mondrian_raps(cal_logits, cal_targets, test_logits, alpha=0.1, k_reg=5, lambda_reg=0.2, randomize=True):
    """
    Hybrid Mondrian-RAPS: Combines class-conditional quantiles (Mondrian) 
    with RAPS regularization for efficiency.
    
    This method computes separate regularized quantiles for each class, achieving:
    1. Per-class coverage guarantees (from Mondrian)
    2. Smaller set sizes via regularization (from RAPS)
    
    Args:
        cal_logits: Calibration set logits (N_cal, num_classes)
        cal_targets: Calibration set true labels (N_cal,)
        test_logits: Test set logits (N_test, num_classes)
        alpha: Miscoverage rate (1-alpha is target coverage)
        k_reg: Regularization starts after top-k classes
        lambda_reg: Regularization penalty weight
        randomize: Whether to use randomization for exact coverage
        
    Returns:
        prediction_sets: Boolean tensor (N_test, num_classes)
        q_hats: Per-class quantiles (num_classes,)
    """
    cal_probs = torch.softmax(cal_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    num_classes = cal_logits.size(1)
    
    # Sort probabilities for APS-style scoring
    cal_probs_sorted, cal_idx_sorted = torch.sort(cal_probs, dim=1, descending=True)
    cal_cum_probs = torch.cumsum(cal_probs_sorted, dim=1)
    
    # Create ranks for regularization
    n_cal = cal_logits.size(0)
    ranks = torch.arange(1, num_classes + 1, device=cal_logits.device).unsqueeze(0).expand(n_cal, -1)
    reg_term = lambda_reg * torch.clamp(ranks - k_reg, min=0)
    
    # Add regularization to cumulative probabilities
    cal_scores_all = cal_cum_probs + reg_term
    
    # Find score for each calibration example's true label
    target_mask = cal_idx_sorted == cal_targets.unsqueeze(1)
    cal_scores = (cal_scores_all * target_mask.float()).sum(dim=1)
    
    # Apply randomization if requested
    if randomize:
        U = torch.rand(n_cal, device=cal_logits.device)
        p_true = cal_probs[torch.arange(n_cal), cal_targets]
        cal_scores = cal_scores - U * p_true
    
    # Compute per-class quantiles (Mondrian aspect)
    q_hats = torch.zeros(num_classes, device=cal_logits.device)
    
    for k in range(num_classes):
        # Get scores for calibration examples of class k
        idx_k = (cal_targets == k)
        scores_k = cal_scores[idx_k]
        
        n_k = scores_k.size(0)
        if n_k == 0:
            # No calibration examples for this class - use conservative quantile
            q_hats[k] = 1.0 + lambda_reg * max(0, num_classes - k_reg)
            continue
            
        # Calculate quantile for this class
        q_level = np.ceil((n_k + 1) * (1 - alpha)) / n_k
        q_level = min(q_level, 1.0)
        
        q_hats[k] = torch.quantile(scores_k, q_level, interpolation='higher')
    
    # Generate prediction sets for test data
    test_probs_sorted, test_idx_sorted = torch.sort(test_probs, dim=1, descending=True)
    test_cum_probs = torch.cumsum(test_probs_sorted, dim=1)
    
    # Create ranks for test set
    n_test = test_logits.size(0)
    test_ranks = torch.arange(1, num_classes + 1, device=test_logits.device).unsqueeze(0).expand(n_test, -1)
    test_reg_term = lambda_reg * torch.clamp(test_ranks - k_reg, min=0)
    test_scores_all = test_cum_probs + test_reg_term
    
    # For each test example, include label y if score(x,y) <= q_hat_y
    # We need to map the sorted scores back to original class indices
    prediction_sets = torch.zeros_like(test_probs, dtype=torch.bool)
    
    for i in range(n_test):
        for j in range(num_classes):
            # Get the original class index for this sorted position
            class_idx = test_idx_sorted[i, j]
            # Check if score at this position <= quantile for this class
            if test_scores_all[i, j] <= q_hats[class_idx]:
                prediction_sets[i, class_idx] = True
    
    # Always include at least top-1 prediction (safety)
    top1_idx = test_idx_sorted[:, 0]
    prediction_sets[torch.arange(n_test), top1_idx] = True
    
    return prediction_sets, q_hats

def predict_with_tta(model, loader, device, num_augments=4):
    """
    Perform Test-Time Augmentation (TTA) to improve robustness.
    Averages predictions over multiple augmented versions of the input.
    """
    import torchvision.transforms as T
    
    # Define TTA transforms (simple flips and crops)
    tta_transform = T.Compose([
        T.RandomHorizontalFlip(p=1.0),
        T.RandomCrop(32, padding=4)
    ])
    
    model.eval()
    logits_list = []
    targets_list = []
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Standard prediction
            logits_sum = torch.softmax(model(inputs), dim=1)
            
            # Augmented predictions
            for _ in range(num_augments):
                # Apply transform manually to the batch
                # We need to clone to avoid modifying original tensor if needed
                aug_inputs = torch.stack([tta_transform(img) for img in inputs])
                aug_probs = torch.softmax(model(aug_inputs), dim=1)
                logits_sum += aug_probs
            
            # Average probabilities
            avg_probs = logits_sum / (num_augments + 1)
            
            # Convert back to log-space (logits) for compatibility with existing functions
            # log(p)
            avg_logits = torch.log(avg_probs + 1e-6)
            
            logits_list.append(avg_logits)
            targets_list.append(targets)
            
    return torch.cat(logits_list), torch.cat(targets_list)
