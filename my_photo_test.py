import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms
from PIL import Image
from model import Model

device = "mps" if torch.backends.mps.is_available() else "cpu"

test_data = datasets.FashionMNIST(
    root='./data',
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

classes = [
    "Футболка/топ", "Брюки", "Свитер", "Платье", "Пальто",
    "Сандалии", "Рубашка", "Кроссовки", "Сумка", "Ботинки",
]


model = torch.load("model.pt", weights_only=False).to(device)

# weights = torch.load("model_weights.pt")
# model.load_state_dict(weights)

image_transforms = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor()
])

image = Image.open("tshirt.jpeg")
image = image_transforms(image)

figure = plt.figure(figsize=(10, 5))

with torch.no_grad():

    image = torch.Tensor.cpu(image).to(device)

    print(image.shape)

    figure.add_subplot(1, 1, 1)

    output = model(image)
    output = output[0]
    output = output.argmax(0)

    pred = classes[output]

    image = image.to("cpu")
    plt.imshow(image.view(28, 28))
    plt.title(pred + "\nФутболка", color="g" if output == 0 else "r")

plt.show()






