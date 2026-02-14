import os
import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import ssl

# Disable SSL verification
ssl._create_default_https_context = ssl._create_unverified_context

# Standard CIFAR-10 normalization
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

def get_cifar10_transforms(augment=False):
    """Get transforms for CIFAR-10."""
    if augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ])

def get_cifar10_loaders(data_dir='./data', batch_size=128, num_workers=2, val_split=0.1):
    """
    Get CIFAR-10 train, validation, and test loaders.
    Splits the training set into train and calibration (val) sets.
    """
    # Train dataset with augmentation
    train_transform = get_cifar10_transforms(augment=True)
    full_train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
    
    # Test dataset
    test_transform = get_cifar10_transforms(augment=False)
    test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_transform)
    
    # Split full_train_dataset into train and calibration (val)
    # We use a fixed seed for reproducibility of the split
    num_train = len(full_train_dataset)
    indices = list(range(num_train))
    split = int(np.floor(val_split * num_train))
    
    np.random.seed(42)
    np.random.shuffle(indices)
    
    train_idx, val_idx = indices[split:], indices[:split]
    
    # Create samplers
    train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
    val_sampler = torch.utils.data.SubsetRandomSampler(val_idx)
    
    # Note: For validation/calibration, we ideally want NO augmentation.
    # However, SubsetRandomSampler just picks indices from the original dataset.
    # If the original dataset has augmentation, the validation set will too.
    # To fix this, we load the train dataset AGAIN without augmentation for the validation split.
    
    val_dataset_no_aug = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=test_transform)
    
    train_loader = DataLoader(
        full_train_dataset, batch_size=batch_size, sampler=train_sampler,
        num_workers=num_workers, pin_memory=True
    )
    
    # Use the non-augmented dataset for calibration/validation
    val_loader = DataLoader(
        val_dataset_no_aug, batch_size=batch_size, sampler=val_sampler,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

class CIFAR_C_Dataset(Dataset):
    """
    Dataset for CIFAR-10-C (Corrupted CIFAR-10).
    Expects data to be in .npy format as provided by the original authors.
    Structure: data_dir/CIFAR-10-C/{corruption}.npy and labels.npy
    """
    def __init__(self, root_dir, corruption, severity, transform=None):
        """
        Args:
            root_dir (str): Path to the directory containing CIFAR-10-C folder.
            corruption (str): Name of the corruption (e.g., 'gaussian_noise').
            severity (int): Severity level (1-5).
            transform (callable, optional): Transform to apply to images.
        """
        self.root_dir = root_dir
        self.corruption = corruption
        self.severity = severity
        self.transform = transform
        
        cifar_c_path = os.path.join(root_dir, 'CIFAR-10-C')
        
        # Check if data exists
        data_path = os.path.join(cifar_c_path, f'{corruption}.npy')
        labels_path = os.path.join(cifar_c_path, 'labels.npy')
        
        if not os.path.exists(data_path) or not os.path.exists(labels_path):
            raise FileNotFoundError(
                f"CIFAR-C data not found at {cifar_c_path}. "
                f"Please download CIFAR-10-C and place it in {root_dir}."
            )
            
        # Load data
        # The .npy files contain 50,000 images (10,000 for each severity 1-5)
        # Images are (50000, 32, 32, 3)
        all_images = np.load(data_path)
        all_labels = np.load(labels_path)
        
        # Select specific severity
        # Severity 1: 0-10000, Severity 2: 10000-20000, etc.
        start_idx = (severity - 1) * 10000
        end_idx = severity * 10000
        
        self.images = all_images[start_idx:end_idx]
        self.labels = all_labels[start_idx:end_idx]
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img = self.images[idx]
        target = int(self.labels[idx])  # Convert to Python int, then PyTorch will make it long
        
        # Convert to PIL Image for consistency with torchvision transforms
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
            
        return img, target

def get_cifar_c_loader(data_dir, corruption, severity, batch_size=128, num_workers=2):
    """Get DataLoader for a specific CIFAR-C corruption and severity."""
    transform = get_cifar10_transforms(augment=False)
    dataset = CIFAR_C_Dataset(data_dir, corruption, severity, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
