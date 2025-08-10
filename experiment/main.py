import torch
import torchvision
import random
import os
import numpy as np
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
from nystrom_attention import Nystromformer
from model import ViT
from tqdm import tqdm  

BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 3e-5
GAMMA = 0.7
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # fallback ke cpu

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def main():
    seed_everything(SEED)

    trainTransform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2023, 0.1994, 0.2010))
    ])

    valid_testTransform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2023, 0.1994, 0.2010))
    ])

    full_train_for_aug = torchvision.datasets.CIFAR10(root='./data', train=True,
                                                      download=True, transform=trainTransform)
    full_train_for_val = torchvision.datasets.CIFAR10(root='./data', train=True,
                                                      download=False, transform=valid_testTransform)
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                                download=True, transform=valid_testTransform)

    valid_size = int(0.1 * len(full_train_for_aug))
    train_size = len(full_train_for_aug) - valid_size

    g = torch.Generator()
    g.manual_seed(SEED)
    indices = torch.randperm(len(full_train_for_aug), generator=g).tolist()
    train_indices = indices[:train_size]
    valid_indices = indices[train_size:]

    train_dataset = Subset(full_train_for_aug, train_indices)
    valid_dataset = Subset(full_train_for_val, valid_indices)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=2)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=2)

    efficient_transformer = Nystromformer(
        dim=512,
        depth=12,
        heads=8,
        num_landmarks=256
    )
    model = ViT(
        image_size=224,
        patch_size=32,
        num_classes=10,
        dim=256,       # lebih kecil
        depth=4,       # layer transformer lebih sedikit
        heads=4,       # jumlah head lebih sedikit
        mlp_dim=512,   # hidden dim mlp lebih kecil
        dropout=0.1,
        emb_dropout=0.1
    ).to(DEVICE)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=GAMMA)
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        epoch_accuracy = 0

        for data, label in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} Training"):
            data = data.to(DEVICE)
            label = label.to(DEVICE)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, label)
            loss.backward()
            optimizer.step()

            acc = (output.argmax(dim=1) == label).float().mean()
            epoch_accuracy += acc.item() / len(train_loader)
            epoch_loss += loss.item() / len(train_loader)

        model.eval()
        epoch_val_loss = 0
        epoch_val_accuracy = 0
        with torch.no_grad():
            for data, label in tqdm(valid_loader, desc=f"Epoch {epoch+1}/{EPOCHS} Validation"):
                data = data.to(DEVICE)
                label = label.to(DEVICE)

                val_output = model(data)
                val_loss = criterion(val_output, label)

                acc = (val_output.argmax(dim=1) == label).float().mean()
                epoch_val_accuracy += acc.item() / len(valid_loader)
                epoch_val_loss += val_loss.item() / len(valid_loader)

        # Save model jika val_loss lebih baik (lebih kecil)
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            print(f"Saved Best Model at Epoch {epoch+1} with val_loss {best_val_loss:.4f}")

        scheduler.step()

        print(f"Epoch {epoch+1}/{EPOCHS} "
            f"- loss: {epoch_loss:.4f} "
            f"- acc: {epoch_accuracy:.4f} "
            f"- val_loss: {epoch_val_loss:.4f} "
            f"- val_acc: {epoch_val_accuracy:.4f}")
if __name__ == '__main__':
    main()
