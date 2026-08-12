import torch
import numpy as np
import matplotlib.pyplot as plt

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

# Use NumPy to create a 2D array of coordinates
Y, X = np.mgrid[
   -1.3:1.3:0.005,
    -2:1:0.005
]


# ============================================================
# Convert NumPy arrays to PyTorch tensors
# ============================================================

x = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(Y, dtype=torch.float32)

# Create complex numbers:
# z = x + yi
z = torch.complex(x, y)

# Copy z for iterative computation
zs = z.clone()

# Store iteration counts
# Use a real-valued tensor because iteration counts are real numbers
ns = torch.zeros(
    z.shape,
    dtype=torch.float32
)


# ============================================================
# Transfer tensors to CPU / GPU device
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

    # Check whether each point has diverged
    not_diverged = torch.abs(zs_) < 4.0

    # Increase the iteration count for points
    # that have not diverged
    ns += not_diverged.float()

    # Update z for the next iteration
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

    # Points with the maximum iteration count
    # are coloured black
    img[a == a.max()] = 0

    # Restrict RGB values to [0, 255]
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
# ============================================================
# Demo 2.1: High-resolution Mandelbrot Zoom
# ============================================================

# Original spacing was 0.005
# Here we use a much smaller spacing
zoom_spacing = 0.0001

# Zoom into a small region of the Mandelbrot set
Y_zoom, X_zoom = np.mgrid[
    0.11:0.15:zoom_spacing,
    -0.76:-0.72:zoom_spacing
]

# Convert to PyTorch tensors
x_zoom = torch.tensor(
    X_zoom,
    dtype=torch.float32,
    device=device
)

y_zoom = torch.tensor(
    Y_zoom,
    dtype=torch.float32,
    device=device
)

# Each pixel represents a complex value c
c_zoom = torch.complex(x_zoom, y_zoom)

# Mandelbrot starts from z0 = 0
z_zoom = torch.zeros_like(c_zoom)

# Store iteration counts
ns_zoom = torch.zeros(
    c_zoom.shape,
    dtype=torch.float32,
    device=device
)

# Keep track of points that have not diverged
active = torch.ones(
    c_zoom.shape,
    dtype=torch.bool,
    device=device
)

# More iterations for finer boundary detail
for i in range(300):

    z_new = z_zoom * z_zoom + c_zoom

    active = active & (
        torch.abs(z_new) < 4.0
    )

    ns_zoom += active.float()

    # Only update points which are still active
    z_zoom = torch.where(
        active,
        z_new,
        z_zoom
    )

# Plot high-resolution zoom
plt.figure(figsize=(10, 10))

plt.imshow(
    processFractal(
        ns_zoom.cpu().numpy()
    ),
    extent=[
        -0.76, -0.72,
        0.11, 0.15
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
# ============================================================
# Demo 2.2: Julia Set
# ============================================================

# Create coordinate grid
Y_julia, X_julia = np.mgrid[
    -1.5:1.5:0.003,
    -1.5:1.5:0.003
]

# Convert to PyTorch tensors
x_julia = torch.tensor(
    X_julia,
    dtype=torch.float32,
    device=device
)

y_julia = torch.tensor(
    Y_julia,
    dtype=torch.float32,
    device=device
)

# For Julia:
# each pixel represents a different initial z0
z_julia = torch.complex(
    x_julia,
    y_julia
)

# c is fixed for the entire image
c_value = complex(-0.8, 0.156)

c_julia = torch.full_like(
    z_julia,
    c_value
)

# Store iteration counts
ns_julia = torch.zeros(
    z_julia.shape,
    dtype=torch.float32,
    device=device
)

active_julia = torch.ones(
    z_julia.shape,
    dtype=torch.bool,
    device=device
)

# Julia iteration
for i in range(300):

    z_new = (
        z_julia * z_julia
        + c_julia
    )

    active_julia = (
        active_julia
        & (torch.abs(z_new) < 4.0)
    )

    ns_julia += active_julia.float()

    z_julia = torch.where(
        active_julia,
        z_new,
        z_julia
    )

# Plot Julia set
plt.figure(figsize=(10, 10))

plt.imshow(
    processFractal(
        ns_julia.cpu().numpy()
    ),
    extent=[
        -1.5, 1.5,
        -1.5, 1.5
    ],
    origin="lower"
)

plt.title(
    "Julia Set: c = -0.8 + 0.156j"
)

plt.xlabel("Real(z0)")
plt.ylabel("Imag(z0)")

plt.tight_layout()
plt.show()