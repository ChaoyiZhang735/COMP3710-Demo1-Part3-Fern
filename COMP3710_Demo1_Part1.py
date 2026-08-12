import torch
import numpy as np
print("PyTorch Version:", torch.__version__)
# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# grid for computing image, subdivide the space
Y, X = np.mgrid[-4.0:4:0.01, -4.0:4:0.01]
#load into PyTorch tensors
x = torch.Tensor(X)
y = torch.Tensor(Y)
#transfer to the GPU device

x = x.to(device)
y = y.to(device)
# Compute Gaussian
z = torch.exp(-(x**2+y**2)/2.0)
#plot
import matplotlib.pyplot as plt
plt.imshow(z.cpu().numpy()) #Updated!
plt.tight_layout()
plt.show()
# ============================================================
# Demo 1: 2D Sine Function
# ============================================================

# Frequency controls the spacing of the stripes
frequency = 0.8

# Theta controls the orientation of the stripes
theta = torch.tensor(
    np.pi / 4,
    dtype=torch.float32,
    device=device
)

# Create a rotated 2D coordinate
rotated = (
    x * torch.cos(theta)
    + y * torch.sin(theta)
)

# Compute 2D sine function
sine_2d = torch.sin(
    2.0 * torch.pi * frequency * rotated
)

# Plot the 2D sine function
plt.figure(figsize=(7, 6))
plt.imshow(
    sine_2d.cpu().numpy()
)
plt.title("2D Sine Function")
plt.tight_layout()
plt.show()


# ============================================================
# Demo 2: Gaussian × Sine = Gabor-like Filter
# ============================================================

# The original variable z is still the Gaussian function
gabor = z * sine_2d

# Plot the modulation result
plt.figure(figsize=(7, 6))
plt.imshow(
    gabor.cpu().numpy()
)
plt.title("Gaussian × Sine = Gabor-like Filter")
plt.tight_layout()
plt.show()