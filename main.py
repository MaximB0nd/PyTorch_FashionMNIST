import torch.accelerator
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor
from torchvision import datasets
from torch import nn
from model import Model
import torch

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=ToTensor()
)

# набор для тестирования
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor()
)

train_loader = DataLoader(training_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=True)

nn_model = Model().to(device)

# test = torch.rand(1, 28, 28).to(device)
#
# result = model(test)
# softmax = Softmax(dim=1)
# pred = softmax(result)
#
# print(pred)

# x, y = next(iter(test_loader))
# x = x.to(device)
# result = model(x)
#
# print(result.shape)

def train(model, loader, loss_fn, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)

        pred = model(data)

        lost = loss_fn(pred, target)
        lost.backward()

        optimizer.step()
        optimizer.zero_grad()

        if batch_idx % 100 == 0:
            print(f"Epoch: {epoch}, batch: {batch_idx}, loss: {lost.item()}")

def test(model, loader, loss_fn):
    model.eval()

    test_loss, correct = 0, 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            pred = model(data)
            test_loss += loss_fn(pred, target).item()
            correct += (pred.argmax(1) == target).type(torch.float).sum().item()

    test_loss /= len(loader.dataset)
    correct /= len(loader.dataset)
    print(f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(nn_model.parameters(), lr=0.001)

for i in range(40):
    train(nn_model, train_loader, loss_fn, optimizer, i)
    test(nn_model, test_loader, loss_fn)

torch.save(nn_model, "model.pth")
torch.save(nn_model.state_dict(), "model_weights.pt")

