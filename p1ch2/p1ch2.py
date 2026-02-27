import torch
import ssl
ssl._create_default_https_context = ssl._create_unverified_context


print(f"VERSION: {torch.version.__version__}")

a = torch.ones(3,3)
b = torch.ones(3,3)


print(f"a: {a}")
print(f"a: {b}")
print(f"a: {a+b}")

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
# Example usage:
a.to(device)
data = a.to(device)

print(data)

## Pretrained
from torchvision import models

# print(dir(models))

alexnet = models.AlexNet()
print(f"alexnet = {alexnet}")

resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
print(f"resnet = {resnet}")
