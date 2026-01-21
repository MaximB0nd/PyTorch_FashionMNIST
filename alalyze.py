import matplotlib.pyplot as plt
import torch
from torchvision import datasets, transforms

from model import Model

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

weights = torch.load("model_weights.pt")
model = Model()

model.load_state_dict(weights)

figure = plt.figure(figsize=(10, 5))
cols, rows = 3, 3

for i in range(1, cols * rows + 1):

    index = torch.randint(len(test_data), size=(1,)).item()
    img, label = test_data[index]
    img = img.view(28, 28)

    with torch.no_grad():
        output = model(img.unsqueeze(0))
        pred_index = output.argmax(1).item()
        figure.add_subplot(rows, cols, i)
        plt.imshow(img, cmap="gray")
        plt.title(f"{classes[pred_index]}\n{classes[label]}", color="g" if pred_index == label else "r")

    plt.axis('off')
plt.tight_layout()
plt.show()


