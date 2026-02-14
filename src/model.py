import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

def get_model(arch='resnet18', num_classes=10, pretrained=False, device='cpu'):
    """
    Get ResNet model modified for CIFAR-10.
    
    Args:
        arch: Model architecture ('resnet18', 'resnet50', 'resnet101')
        num_classes: Number of output classes (10 for CIFAR-10)
        pretrained: If True, use ImageNet pre-trained weights
        device: Device to place model on
        
    Returns:
        Modified ResNet model
    """
    from torchvision.models import resnet18, resnet50, resnet101
    from torchvision.models import ResNet18_Weights, ResNet50_Weights, ResNet101_Weights
    
    print(f"Initializing {arch}...")
    
    if arch == 'resnet18':
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
    elif arch == 'resnet50':
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet50(weights=weights)
    elif arch == 'resnet101':
        weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
        model = resnet101(weights=weights)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
        
    if pretrained:
        print(f"Loaded ImageNet pre-trained weights for {arch}")
    else:
        print(f"Training {arch} from scratch...")
    
    # Modify the last fully connected layer for CIFAR-10 (10 classes)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model = model.to(device)
    return model

def get_resnet18(num_classes=10, pretrained=False, device='cpu'):
    return get_model('resnet18', num_classes, pretrained, device)

