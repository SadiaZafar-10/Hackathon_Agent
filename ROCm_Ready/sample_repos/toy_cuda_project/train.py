import torch
import torch.nn as nn


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(128, 10)

    def forward(self, x):
        return self.fc(x)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyNet().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.randn(32, 128).to(device)
    y = torch.randint(0, 10, (32,)).cuda()

    for step in range(5):
        optimizer.zero_grad()
        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        print(f"step {step}: loss={loss.item():.4f}")


if __name__ == "__main__":
    train()
