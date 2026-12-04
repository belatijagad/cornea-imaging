import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from cornea.plot_style import INK, STYLE, figure_grid, save_figure


@plt.rc_context(STYLE)
def plot_specificity(metrics, output_path, threshold=0.5, show=True):
    fig, axes = figure_grid(1, 1, (8, 4.8), "Specificity by epoch")
    ax = axes[0, 0]
    for label, rows in metrics.groupby("label", sort=False):
        ax.plot(rows["epoch"], rows["specificity"], marker="o", label=label)
    macro = metrics.groupby("epoch")["specificity"].mean()
    ax.plot(macro.index, macro, linestyle="--", color=INK, label="Macro average")
    ax.set(xlabel="Epoch", ylabel="Specificity", ylim=(0, 1.05), xticks=macro.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y")
    ax.legend(title=f"Decision threshold {threshold:g}")
    save_figure(fig, output_path, show=show)
