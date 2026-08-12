import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# COMP3710 Demo 1 - Part 3
# Chapter 6.6: Chaos Game for the Fern
#
# Book basis:
#   Peitgen, Jürgens & Saupe, Fractals for the Classroom,
#   §6.6 "Program of the Chapter: Chaos Game for the Fern"
#
# The affine coefficients and map-selection probabilities below
# are taken from the chapter's BASIC program, with translations
# normalised by the book's display width w.
#
# PyTorch adaptation:
#   The book follows one sequential chaos-game point.
#   Here we run many independent chaos-game chains in parallel,
#   so the main affine-map computation is tensorised and can run
#   efficiently on CUDA.
# ============================================================

print("PyTorch Version:", torch.__version__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Reproducible random map choices
torch.manual_seed(3710)

# ------------------------------------------------------------
# 1. Four affine maps from Chapter 6.6
#
# Each map has the form:
#
#     [x_new]   [a b] [x]   [e]
#     [y_new] = [c d] [y] + [f]
#
# The book scales e and f by a display width w. Here we divide
# all coordinates by w, so the translation values are normalised.
# ------------------------------------------------------------

TRANSFORMS = torch.tensor(
    [
        # Map 1: stem
        [[ 0.000,  0.000],
         [ 0.000,  0.270]],

        # Map 2: right leaf
        [[-0.139,  0.263],
         [ 0.246,  0.224]],

        # Map 3: left leaf
        [[ 0.170, -0.215],
         [ 0.222,  0.176]],

        # Map 4: top / dominant fern structure
        [[ 0.781,  0.034],
         [-0.032,  0.739]],
    ],
    dtype=torch.float32,
    device=device,
)

TRANSLATIONS = torch.tensor(
    [
        [0.5000,  0.0000],
        [0.5700, -0.0360],
        [0.4080,  0.0893],
        [0.1075,  0.2700],
    ],
    dtype=torch.float32,
    device=device,
)

# Chapter 6.6 uses:
# Map 1:  2%
# Map 2: 15%
# Map 3: 13%
# Map 4: 70%
PROBABILITIES = torch.tensor(
    [0.02, 0.15, 0.13, 0.70],
    dtype=torch.float32,
    device=device,
)


def generate_fern(
    num_chains=4096,
    num_steps=260,
    burn_in=20,
):
    """
    Generate the fern using many chaos-game chains in parallel.

    The book's algorithm repeatedly:
      1. chooses one affine map according to its probability,
      2. applies that map to the current point,
      3. draws the new point.

    A single trajectory is sequential because each point depends on
    the previous point. To make PyTorch parallelism a major part of
    the algorithm, this implementation advances thousands of
    independent trajectories at the same time.

    Returns
    -------
    samples : [N, 2] tensor
        Generated fern points after burn-in.
    map_counts : [4] tensor
        Number of times each affine map was selected.
    """

    # Chapter 6.6 starts from the fixed point of Map 1:
    # x = e1, y = 0. In normalised coordinates: (0.5, 0).
    points = torch.zeros(
        (num_chains, 2),
        dtype=torch.float32,
        device=device,
    )
    points[:, 0] = 0.5

    samples = []
    map_counts = torch.zeros(
        4,
        dtype=torch.int64,
        device=device,
    )

    for step in range(num_steps):

        # One random map choice per independent chain.
        map_index = torch.multinomial(
            PROBABILITIES,
            num_chains,
            replacement=True,
        )

        map_counts += torch.bincount(
            map_index,
            minlength=4,
        )

        # Select the corresponding affine matrices/translations.
        A = TRANSFORMS[map_index]       # [B, 2, 2]
        b = TRANSLATIONS[map_index]     # [B, 2]

        # Vectorised affine transformation:
        #
        # p_new = A p + b
        #
        # This applies thousands of independent transformations in
        # one PyTorch batch and is the main GPU-parallel component.
        points = (
            torch.bmm(
                A,
                points.unsqueeze(-1),
            ).squeeze(-1)
            + b
        )

        # Ignore the first few steps so initialisation does not
        # visibly bias the final attractor.
        if step >= burn_in:
            samples.append(points.clone())

    return torch.cat(samples, dim=0), map_counts


def box_counting_analysis(points):
    """
    Estimate a box-counting dimension from the generated point cloud.

    This is an additional analysis for the Demo 1 AI-use requirement.
    It is an empirical estimate, not a dimension value stated in
    Chapter 6.6.

    For a grid with side length epsilon:

        N(epsilon) ~ epsilon^(-D)

    therefore:

        log N(epsilon) ~ D log(1/epsilon) + constant
    """

    # Normalise the point cloud into [0,1]^2.
    mins = points.min(dim=0).values
    maxs = points.max(dim=0).values

    normalised = (
        (points - mins)
        / (maxs - mins + 1e-12)
    )

    normalised = torch.clamp(
        normalised,
        0.0,
        1.0 - 1e-7,
    )

    grid_sizes = torch.tensor(
        [8, 16, 32, 64, 128, 256],
        dtype=torch.int64,
        device=device,
    )

    occupied_counts = []

    for grid_size in grid_sizes.tolist():

        # Convert each point to an integer grid-cell coordinate.
        cells = torch.floor(
            normalised * grid_size
        ).to(torch.int64)

        # Convert the 2D cell coordinate to one unique integer.
        linear_index = (
            cells[:, 1] * grid_size
            + cells[:, 0]
        )

        # Count occupied grid cells.
        occupied_counts.append(
            torch.unique(linear_index).numel()
        )

    occupied_counts = torch.tensor(
        occupied_counts,
        dtype=torch.float64,
        device=device,
    )

    log_inv_epsilon = torch.log(
        grid_sizes.to(torch.float64)
    )
    log_N = torch.log(occupied_counts)

    # Fit middle scales to reduce coarse-grid and finite-sample effects.
    fit_slice = slice(1, 5)  # 16, 32, 64, 128

    x = log_inv_epsilon[fit_slice]
    y = log_N[fit_slice]

    design = torch.stack(
        [x, torch.ones_like(x)],
        dim=1,
    )

    solution = torch.linalg.lstsq(
        design,
        y.unsqueeze(1),
    ).solution.squeeze(1)

    estimated_dimension = solution[0]

    return (
        grid_sizes,
        occupied_counts,
        estimated_dimension,
        solution,
    )


def main():

    print()
    print("=== Chapter 6.6 Chaos Game Fern ===")

    samples, map_counts = generate_fern()

    total_map_choices = map_counts.sum()
    observed_probabilities = (
        map_counts.to(torch.float64)
        / total_map_choices
    )

    print(f"Generated fern points: {samples.shape[0]:,}")

    print()
    print("Book probability vs observed frequency:")
    for i in range(4):
        print(
            f"Map {i + 1}: "
            f"target={PROBABILITIES[i].item():.2%}, "
            f"observed={observed_probabilities[i].item():.2%}"
        )

    # --------------------------------------------------------
    # Output 1: Fern image
    # --------------------------------------------------------

    samples_np = samples.detach().cpu().numpy()

    plt.figure(figsize=(7, 10))
    plt.scatter(
        samples_np[:, 0],
        samples_np[:, 1],
        s=0.08,
        alpha=0.45,
    )

    plt.title("Chaos Game Fern — Chapter 6.6")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.tight_layout()

    plt.savefig(
        "fern_chaos_game.png",
        dpi=180,
        bbox_inches="tight",
    )

    # --------------------------------------------------------
    # Output 2: Verify random-map probabilities
    # --------------------------------------------------------

    target = PROBABILITIES.detach().cpu().numpy()
    observed = observed_probabilities.detach().cpu().numpy()

    positions = np.arange(4)
    width = 0.36

    plt.figure(figsize=(7, 5))
    plt.bar(
        positions - width / 2,
        target,
        width=width,
        label="Book probability",
    )
    plt.bar(
        positions + width / 2,
        observed,
        width=width,
        label="Observed frequency",
    )

    plt.xticks(
        positions,
        ["Map 1", "Map 2", "Map 3", "Map 4"],
    )
    plt.ylabel("Probability")
    plt.title(
        "Chaos-game Map Selection: Target vs Observed"
    )
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "map_probability_check.png",
        dpi=180,
        bbox_inches="tight",
    )

    # --------------------------------------------------------
    # Output 3: empirical box-counting analysis
    # --------------------------------------------------------

    (
        grid_sizes,
        occupied_counts,
        estimated_dimension,
        fit_solution,
    ) = box_counting_analysis(samples)

    print()
    print(
        "Empirical box-counting estimate:",
        f"{estimated_dimension.item():.4f}",
    )

    log_inv_epsilon = torch.log(
        grid_sizes.to(torch.float64)
    )
    log_N = torch.log(occupied_counts)

    fit_line = (
        fit_solution[0] * log_inv_epsilon
        + fit_solution[1]
    )

    plt.figure(figsize=(7, 5))
    plt.plot(
        log_inv_epsilon.cpu().numpy(),
        log_N.cpu().numpy(),
        marker="o",
        label="Box counts",
    )
    plt.plot(
        log_inv_epsilon.cpu().numpy(),
        fit_line.cpu().numpy(),
        linestyle="--",
        label="Linear fit",
    )

    plt.xlabel(
        "log(1 / epsilon) [= log(grid size)]"
    )
    plt.ylabel("log N(epsilon)")
    plt.title(
        "Fern Box-counting Estimate "
        f"≈ {estimated_dimension.item():.4f}"
    )
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "fern_box_counting.png",
        dpi=180,
        bbox_inches="tight",
    )

    # Save numerical analysis as CSV.
    with open(
        "analysis_results.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["grid_size", "occupied_boxes"]
        )

        for grid_size, count in zip(
            grid_sizes.cpu().tolist(),
            occupied_counts.cpu().tolist(),
        ):
            writer.writerow(
                [int(grid_size), int(count)]
            )

        writer.writerow([])
        writer.writerow(
            [
                "estimated_box_counting_dimension",
                estimated_dimension.item(),
            ]
        )

        writer.writerow([])
        writer.writerow(
            [
                "map",
                "book_probability",
                "observed_probability",
            ]
        )

        for i in range(4):
            writer.writerow(
                [
                    i + 1,
                    target[i],
                    observed[i],
                ]
            )

    plt.show()


if __name__ == "__main__":
    main()
