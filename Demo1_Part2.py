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
# Create a grid in the complex plane
# ============================================================

Y, X = np.mgrid[
    -1.3:1.3:0.005,
    -2:1:0.005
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
# Mandelbrot Set
# ============================================================

for i in range(200):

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
    """
    Display an array of iteration counts
    as a colourful fractal image.
    """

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

    # Points with maximum iteration count are black
    img[a == a.max()] = 0

    img = np.uint8(
        np.clip(img, 0, 255)
    )

    return img


# ============================================================
# Plot
# ============================================================

plt.figure(figsize=(16, 10))

plt.imshow(
    processFractal(
        ns.cpu().numpy()
    )
)

plt.title("Mandelbrot Set")
plt.tight_layout(pad=0)

plt.show()