#这是一个预测程序
import torch
import torch.nn as nn
from torchvision import transforms,datasets
model=nn.Sequential(
    nn.Flatten(),
    nn.Linear(28*28,256),
    nn.ReLU(),
    nn.Linear(256,10)
)
#加载训练好的模型
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()
#加载测试数据
transforms=transforms.ToTensor()
test_data=datasets.MNIST(root='./data',train=False,download=True,transform=transforms)
image,label=test_data[0]
#增加一个维度,因为模型需要输入一个batch的数据,即使只有一张图片,也需要增加一个维度   
image=image.unsqueeze(0)
#预测结果
with torch.no_grad():
    output=model(image)
    predict=torch.argmax(output,dim=1)
    print("真实数字",label)
    print("预测结果:",predict.item())
import matplotlib.pyplot as plt
plt.imshow(image.squeeze(),cmap="gray")    #显示图片
plt.title(f"Predicted:{predict.item()}")
plt.show()