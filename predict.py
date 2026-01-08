
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

# 从我们的main.py中，导入两种模型的定义
from main import ResNet32, SEResNet32

# --- 0. 添加命令行参数解析 ---
parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 Prediction')
parser.add_argument('--model', default='seresnet32', type=str, help='model to use for prediction (resnet32 or seresnet32)')
parser.add_argument('--image_index', default=150, type=int, help='index of the image in the test set to predict (0-9999)')
args = parser.parse_args()

# --- 1. 准备工作 ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 准备要预测的图片
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])
testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# 从命令行参数获取要预测的图片索引
image_to_predict, true_label = testset[args.image_index] 
image_to_predict_for_model = image_to_predict.unsqueeze(0).to(device)

# CIFAR-10的类别名称
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# --- 2. 加载模型 (★ 核心修改处 ★) ---
print(f"==> Loading model: {args.model}")

# 根据命令行参数，决定创建哪个模型结构，并指定对应的存档文件路径
if args.model == 'resnet32':
    net = ResNet32().to(device)
    checkpoint_path = './checkpoint/resnet32_ckpt.pth'
elif args.model == 'seresnet32':
    net = SEResNet32().to(device)
    checkpoint_path = './checkpoint/seresnet32_ckpt.pth'
else:
    print(f"Error: Unknown model type '{args.model}'. Please choose 'resnet32' or 'seresnet32'.")
    exit()

# 检查存档文件是否存在
if not os.path.exists(checkpoint_path):
    print(f"Error: Checkpoint file not found at '{checkpoint_path}'!")
    print(f"Please make sure you have trained the '{args.model}' model first.")
    exit()

# 加载存档文件
checkpoint = torch.load(checkpoint_path)
# 处理DataParallel带来的'module.'前缀问题
from collections import OrderedDict
new_state_dict = OrderedDict()
# 检查checkpoint['net']是否存在，防止文件内容错误
if 'net' in checkpoint:
    for k, v in checkpoint['net'].items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    net.load_state_dict(new_state_dict)
else:
    # 兼容直接保存state_dict的情况
    net.load_state_dict(checkpoint)


# 必须切换到评估模式！
net.eval()

# --- 3. 进行预测 ---
with torch.no_grad(): 
    outputs = net(image_to_predict_for_model)
    _, predicted_index = torch.max(outputs, 1)
    
    predicted_class = classes[predicted_index.item()]
    true_class = classes[true_label]

    print(f'模型预测这张图片是: {predicted_class}')
    print(f'这张图片的真实类别是: {true_class}')

# --- 4. 显示图片 ---
# 从数据集中获取未经标准化的原始图片用于显示
raw_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True)
raw_image_to_show, _ = raw_testset[args.image_index]

plt.figure(figsize=(3,3)) 
# 在标题中也注明是哪个模型做的预测
plt.title(f'模型: {args.model.upper()}\n真实类别: {true_class}\n预测结果: {predicted_class}')
plt.imshow(raw_image_to_show)
plt.axis('off') 
plt.show()