import math

import matplotlib.pyplot as plt
import torch


def sierpinski(size=1024, angle=0):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    values = torch.arange(size, dtype=torch.int64, device=device)

    Y, X = torch.meshgrid(values, values, indexing="ij")

    mask = (
        (X <= Y)
        & (torch.bitwise_and(X, Y - X) == 0)
    )

    x = X[mask].float()
    y = Y[mask].float()

    px = x - y / 2
    py = -y * math.sqrt(3) / 2

    theta = math.radians(angle)

    plot_x = px * math.cos(theta) - py * math.sin(theta)
    plot_y = px * math.sin(theta) + py * math.cos(theta)

    plot_x = plot_x.cpu().numpy()
    plot_y = plot_y.cpu().numpy()

    fig, ax = plt.subplots(figsize=(15, 15))

    ax.scatter(
        plot_x,
        plot_y,
        s=4,
        c="black",
        marker="s"
    )

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Sierpinski Gasket")

    plt.tight_layout()
    plt.show()

    dimension = math.log(3) / math.log(2)
    print(f"Number of black points: {mask.sum().item()}")
    print(f"Fractal dimension: {dimension:.4f}")


if __name__ == "__main__":
    sierpinski(
        size=1024,
        angle=0
    )
