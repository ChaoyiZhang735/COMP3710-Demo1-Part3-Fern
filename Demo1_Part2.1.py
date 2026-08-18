import torch
import numpy as np
import matplotlib.pyplot as plt

print("PyTorch Version:", torch.__version__)

# ============================================================
# Device configuration
# ============================================================

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using device:", device)


# ============================================================
# Create a HIGH-RESOLUTION zoom grid
# ============================================================

# Original spacing:
# 0.005
#
# New spacing:
# 0.0001
#
# We also zoom into a much smaller region.

Y, X = np.mgrid[
    0.11:0.15:0.0001,
    -0.76:-0.72:0.0001
]


# ============================================================
# Convert NumPy arrays to PyTorch tensors
# ============================================================

x = torch.Tensor(X)
y = torch.Tensor(Y)

# Create complex numbers
z = torch.complex(x, y)

# Copy z for iterative computation
zs = z.clone()

# Store iteration counts
ns = torch.zeros_like(z)


# ============================================================
# Transfer tensors to GPU / CPU
# ============================================================

z = z.to(device)
zs = zs.to(device)
ns = ns.to(device)


# ============================================================
# High-resolution Mandelbrot Set
# ============================================================

for i in range(300):

    # Compute:
    # z_(n+1) = z_n^2 + c
    zs_ = zs * zs + z

    # Check whether the point has diverged
    not_diverged = torch.abs(zs_) < 4.0

    # Count iterations
    ns += not_diverged

    # Update z
    zs = zs_


# ============================================================
# Colour processing
# ============================================================

def processFractal(a):

    a_cyclic = (
        6.28 * a / 20.0
    ).reshape(
        list(a.shape) + [1]
    )

    img = np.concatenate(
        [
            10 + 20 * np.cos(a_cyclic),
            30 + 50 * np.sin(a_cyclic),
            155 - 80 * np.cos(a_cyclic)
        ],
        axis=2
    )

    img[a == a.max()] = 0

    img = np.uint8(
        np.clip(img, 0, 255)
    )

    return img


# ============================================================
# Plot
# ============================================================

plt.figure(figsize=(10, 10))

plt.imshow(
    processFractal(
        ns.cpu().numpy()
    ),
    extent=[
        -0.76,
        -0.72,
        0.11,
        0.15
    ],
    origin="lower"
)

plt.title(
    "High-resolution Mandelbrot Zoom"
)

plt.xlabel("Real(c)")
plt.ylabel("Imag(c)")

plt.tight_layout()
plt.show()