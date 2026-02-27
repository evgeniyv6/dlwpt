import torch
import ssl
from torchvision import transforms, models
from PIL import Image
ssl._create_default_https_context = ssl._create_unverified_context


img = Image.open("./data/p1ch2/images/labrador.jpg")


preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )])

print(img)

img_t = preprocess(img)
batch_t = torch.unsqueeze(img_t, 0)

resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
resnet.eval()

out = resnet(batch_t)

with open("./data/p1ch2/imagenet_classes.txt") as f:
    labels = [line.strip() for line in f.readlines()]

_, index = torch.max(out, 1)

percentage = torch.nn.functional.softmax(out, dim=1)[0] * 100
print(labels[index[0]], percentage[index[0]].item())

_, indices = torch.sort(out, descending=True)
res = [(labels[idx], percentage[idx].item()) for idx in indices[0][:5]]

print(f"res = {res}")