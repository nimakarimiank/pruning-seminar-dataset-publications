import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches


def generate_pruning_granularity_plot():
    # Common settings
    matrix_size = (8, 8)
    cmap = 'Blues'

    # Create figure and axes
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # 1. Unstructured Pruning (Fine Grained)
    # Logic: Randomly prune individual weights
    np.random.seed(42)
    data_unstructured = np.random.choice([0, 1], size=matrix_size, p=[0.5, 0.5])

    # 2. Semi-structured Pruning (Pattern-based / N:M)
    # Logic: 2:4 Sparsity (In every block of 4, 2 must be zero)
    data_semi = np.ones(matrix_size)
    for r in range(matrix_size[0]):
        for c in range(0, matrix_size[1], 4):
            # Create a block of 4
            block = np.array([1, 1, 0, 0])
            np.random.shuffle(block)
            data_semi[r, c:c+4] = block

    # 3. Structured Pruning (Coarse Grained)
    # Logic: Remove whole columns (representing filters/channels)
    data_structured = np.ones(matrix_size)
    # Prune specific columns completely
    cols_to_prune = [1, 3, 6, 7]
    data_structured[:, cols_to_prune] = 0

    # List for iteration
    datasets = [
        ("Structured Pruning", data_structured, "Coarsest Granularity",
         "Removes whole structures (Filters/Layers).\nUniversal Speedup (Hardware agnostic).\nLower accuracy at high prune rates."),
        ("Semi-structured Pruning", data_semi, "Medium Granularity",
         "Pattern-based (e.g., N:M sparsity).\nBalances flexibility and structure.\nOften optimized for specific hardware."),
                ("Unstructured Pruning", data_unstructured, "Finest Granularity",
         "Removes individual weights anywhere.\nHigh flexibility, requires specific hardware\nfor speedup (e.g., Sparse Tensor Cores).")

    ]

    for i, (title, data, subtitle, desc) in enumerate(datasets):
        ax = axes[i]

        # Plot matrix
        # We mask the 0s to make them white (empty), and 1s are blue (weights)
        np.ma.masked_where(data == 0, data)

        # Draw grid lines
        for x in range(matrix_size[1] + 1):
            ax.axvline(x - 0.5, color='gray', lw=0.5)
        for y in range(matrix_size[0] + 1):
            ax.axhline(y - 0.5, color='gray', lw=0.5)

        # Plot the active weights
        ax.imshow(data, cmap=cmap, vmin=0, vmax=1.2, aspect='equal')

        # Add 'X' or distinct visual for pruned weights for clarity
        rows, cols = np.where(data == 0)
        ax.scatter(cols, rows, marker='x', color='lightgray', s=30, alpha=0.7)

        # Styling
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=16, fontweight='bold', pad=15)

        # Subtitle
        ax.text(0.5, -0.1, subtitle, transform=ax.transAxes,
                ha='center', va='top', fontsize=12, style='italic', color='darkred')

        # Description
        ax.text(0.5, -0.2, desc, transform=ax.transAxes,
                ha='center', va='top', fontsize=10, wrap=True)

    # Add a large arrow at the bottom to indicate the spectrum
    arrow = patches.FancyArrowPatch((0.1, 0.05), (0.9, 0.05), transform=fig.transFigure,
                                    mutation_scale=20, color='black', arrowstyle='-|>', lw=2)
    fig.patches.append(arrow)

    # Arrow Labels
    fig.text(0.1, 0.08, "", ha='left', fontsize=11, fontweight='bold', color='gray')
    fig.text(0.9, 0.08, "", ha='right', fontsize=11, fontweight='bold', color='gray')
    fig.text(0.5, 0.02, "", ha='center', fontsize=14, fontweight='bold')

    # Save
    filename = 'pruning_granularity_spectrum.png'
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    return filename


if __name__ == '__main__':
    out = generate_pruning_granularity_plot()
    print(out)