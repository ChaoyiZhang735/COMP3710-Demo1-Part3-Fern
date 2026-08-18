import torch
import numpy as np

print("PyTorch Version:", torch.__version__)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


Y, X = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]


x = torch.Tensor(X)
y = torch.Tensor(Y)

x = x.to(device)
y = y.to(device)


frequency = 0.8

theta = torch.tensor(
    np.pi / 4,
    dtype=torch.float32,
    device=device
)

rotated = (
    x * torch.cos(theta)
    + y * torch.sin(theta)
)


z = torch.sin(
    2.0 * torch.pi * frequency * rotated
)


import matplotlib.pyplot as plt

plt.imshow(z.cpu().numpy())
plt.title("2D Sine Function")
plt.tight_layout()
plt.show()