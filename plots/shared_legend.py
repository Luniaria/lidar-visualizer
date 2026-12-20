import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable


def make_shared_legend(output_pdf='maritime_shared_legend_compact.pdf',
                       output_png='maritime_shared_legend_compact.png'):
    cruiser_color = (255/255, 20/255, 143/255)
    kayak_color = (0/255, 204/255, 217/255)

    ring_colors = [
        (44/255, 255/255, 38/255),
        (158/255, 255/255, 38/255),
        (215/255, 255/255, 38/255),
        (244/255, 255/255, 38/255),
        (255/255, 209/255, 38/255),
        (255/255, 161/255, 41/255),
    ]
    ring_cmap = LinearSegmentedColormap.from_list('ring_visible', ring_colors)

    fig = plt.figure(figsize=(7, 0.75), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')

    handles = [
        Line2D([0], [0], marker='s', linestyle='None',
               markerfacecolor=cruiser_color, markeredgecolor='none',
               markersize=7, label='Annotated day cruiser'),
        Line2D([0], [0], marker='s', linestyle='None',
               markerfacecolor=kayak_color, markeredgecolor='none',
               markersize=7, label='Annotated kayak'),
    ]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(0.0, 0.60),
              ncol=2, frameon=False, handlelength=0.7, handletextpad=0.5,
              columnspacing=1.1, fontsize=11.5, borderaxespad=0)

    cax = fig.add_axes([0.72, 0.51, 0.25, 0.12])
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=ring_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_ticks([])
    cbar.outline.set_linewidth(0.7)
    cbar.set_label('Non-vessel returns (LiDAR ring)', fontsize=10, labelpad=2)

    fig.savefig(output_pdf, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(output_png, bbox_inches='tight', pad_inches=0.02, dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdf', default='maritime_shared_legend_compact.pdf')
    parser.add_argument('--png', default='maritime_shared_legend_compact.png')
    args = parser.parse_args()
    make_shared_legend(args.pdf, args.png)
