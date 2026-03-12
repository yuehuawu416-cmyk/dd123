import torch
import torch.nn as nn
#相当于给torch中的nn模块起了个别名,方便使用
import torch.optim as optim
#同理,相当于给torch中的optim模块起了个别名,方便使用
from torchvision import datasets, transforms
#torchvision是一个专门用于计算机视觉的库,其中的datasets模块提供了许多常用的数据集,transforms模块提供了数据预处理的功能
transform =transforms.ToTensor()
#ToTensor()是transforms模块中的一个转换函数,将PIL Image或numpy.ndarray转换为Tensor
train_data=datasets.MNIST(root='./data', train=True, download=True, transform=transform)
train_loader=torch.utils.data.DataLoader(train_data, batch_size=2, shuffle=True,num_workers=0)

#数据处理（这里我仍然存在一些疑惑）
model=nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28,256),
    nn.ReLU(),
    nn.Linear(256,10)
)
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
for epoch in range(2):
    for images, labels in train_loader:
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"epoch {epoch} loss {loss.item():.4f}")
torch.save(model.state_dict(),"mnist_model.pth")