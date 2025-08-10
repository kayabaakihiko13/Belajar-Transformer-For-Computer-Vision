from matplotlib import pyplot as plt
import torch
import torchvision
from torch.utils.data import DataLoader
from model import ViT  # pastikan path ini sesuai
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64

def test():
    # Load test transform (sama seperti waktu training validasi)
    testTransform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((224, 224)),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                         (0.2023, 0.1994, 0.2010))
    ])

    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                                download=True, transform=testTransform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, num_workers=2)

    # Buat model, parameter harus sama dengan yang dipakai training
    model = ViT(
        image_size=224,
        patch_size=32,
        num_classes=10,
        dim=256,
        depth=4,
        heads=4,
        mlp_dim=512,
        dropout=0.1,
        emb_dropout=0.1
    ).to(DEVICE)

    # Load weight terbaik
    model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
    model.eval()

    def load_image(image_path):
        img = Image.open(image_path).convert('RGB')
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        ])
        img = transform(img).unsqueeze(0).to(DEVICE)
        return img
    def predict(image_path):
        img = load_image(image_path)
        with torch.no_grad():
            output = model(img)
            _, predicted = torch.max(output, 1)
        return predicted.item()
    image_path = "3242ff0bad294e858e2399fd8cee9d78.jpg"
    predicted_class = predict(image_path)
    # Tampilkan gambar dan hasil prediksi
    img = Image.open(image_path)
    plt.imshow(img)
    plt.title(f'Predicted Class: {predicted_class}')
    plt.show()
    # correct = 0
    # total = 0

    # with torch.no_grad():
    #     for data, label in test_loader:
    #         data = data.to(DEVICE)
    #         label = label.to(DEVICE)
    #         output = model(data)
    #         preds = output.argmax(dim=1)
    #         correct += (preds == label).sum().item()
    #         total += label.size(0)

    # print(f"Test Accuracy: {correct / total * 100:.2f}%")

if __name__ == '__main__':
    test()
