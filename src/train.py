import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

from src.dataset import get_cifar10_loaders
from src.model import get_model
from src.utils import set_seed, get_device
from src.calibration import ModelWithTemperature

def train(args):
    set_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Data Loaders
    train_loader, val_loader, test_loader = get_cifar10_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Model
    model = get_model(arch=args.arch, num_classes=10, pretrained=args.pretrained, device=device)
    
    # Optimizer and Scheduler
    # Use lower learning rate for fine-tuning pre-trained models
    if args.pretrained:
        # Fine-tuning: smaller learning rate
        lr = args.lr * 0.1  # Typically 0.01 for fine-tuning
        print(f"Fine-tuning with lr={lr}")
    else:
        # Training from scratch
        lr = args.lr
        print(f"Training from scratch with lr={lr}")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    
    # Training Loop
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            pbar.set_postfix({'Loss': train_loss / (total/inputs.size(0)), 'Acc': 100.*correct/total})
        
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        val_acc = 100. * val_correct / val_total
        print(f"Validation Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            print("Saving best model...")
            if not os.path.exists(args.checkpoint_dir):
                os.makedirs(args.checkpoint_dir)
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, f'{args.arch}_cifar10.pth'))

    print("Training finished.")
    
    # Load best model
    model.load_state_dict(torch.load(os.path.join(args.checkpoint_dir, f'{args.arch}_cifar10.pth')))
    model = model.to(device)
    
    # Temperature Scaling
    print("Performing Temperature Scaling...")
    scaled_model = ModelWithTemperature(model, device)
    scaled_model.set_temperature(val_loader)
    
    torch.save(scaled_model.state_dict(), os.path.join(args.checkpoint_dir, f'{args.arch}_cifar10_scaled.pth'))
    print("Saved scaled model.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train ResNet on CIFAR-10')
    parser.add_argument('--data_dir', type=str, default='./data', help='Data directory')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='Checkpoint directory')
    parser.add_argument('--arch', type=str, default='resnet18', choices=['resnet18', 'resnet50', 'resnet101'], help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.1, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--pretrained', action='store_true', help='Use ImageNet pre-trained weights')
    
    args = parser.parse_args()
    train(args)
