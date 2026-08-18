import torch
import numpy as np

print("PyTorch Version:", torch.__version__)


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

Y, X = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]

x = torch.Tensor(X)
y = torch.Tensor(Y)

x = x.to(device)
y = y.to(device)

z = torch.exp(-(x**2 + y**2) / 2.0)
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

sine_2d = torch.sin(
    2.0 * torch.pi * frequency * rotated
)

gabor = z * sine_2d

import matplotlib.pyplot as plt

plt.imshow(gabor.cpu().numpy())
plt.title("Gaussian × Sine = Gabor-like Filter")
plt.tight_layout()
plt.show()