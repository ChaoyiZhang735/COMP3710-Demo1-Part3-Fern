import torch
import numpy as np
import matplotlib.pyplot as plt

print("PyTorch Version:", torch.__version__)

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("Using device:", device)


Y, X = np.mgrid[
    -1.5:1.5:0.003,
    -1.5:1.5:0.003
]


x = torch.Tensor(X)
y = torch.Tensor(Y)


zs = torch.complex(x, y)

# Fixed value of c
c = torch.tensor(
    complex(-0.8, 0.156),
    dtype=torch.complex64
)


ns = torch.zeros_like(zs)


zs = zs.to(device)
c = c.to(device)
ns = ns.to(device)



for i in range(300):

    zs_ = zs * zs + c

    not_diverged = torch.abs(zs_) < 4.0

    ns += not_diverged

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

plt.figure(figsize=(10, 10))

plt.imshow(
    processFractal(
        ns.cpu().numpy()
    ),
    extent=[
        -1.5,
        1.5,
        -1.5,
        1.5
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