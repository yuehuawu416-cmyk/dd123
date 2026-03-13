
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets,transforms
transform=transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3),  # 卷积层1
    nn.ReLU(),
    nn.MaxPool2d(2),                  # 池化

    nn.Conv2d(32, 64, kernel_size=3), # 卷积层2
    nn.ReLU(),
    nn.MaxPool2d(2),

    nn.Flatten(),
    nn.Linear(1600, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

#训练流程
#优化器和损失
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(5):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
print(epoch,loss.item())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)