import numpy as np
import matplotlib.colors as mcolors
from matplotlib import colormaps
from matplotlib.colors import (ListedColormap, LinearSegmentedColormap,
                               BoundaryNorm, Normalize)
from matplotlib.cm import ScalarMappable

# ==================================================================
#                          MAIN COLORS
# ==================================================================

PINK, BLUE = "#C03A74", "#273B9C"
CONTROL = BLUE
CONTROL2 = BLUE
CONSENSUS = PINK
CONSENSUS2 = PINK

CONTROL_MEAN = "#B074F4"
CONTROL_MEAN2 ="#8D7CC8"
CONSENSUS_MEAN = "#7DA9D6"
CONSENSUS_MEAN2 = "#B65981"
CONSENSUS_FIX = "#DC7318" # "#314AC7"
CONSENSUS_FIX2 = "#7DA9D6"
CONTROL_GMEAN = "#74B4F4"

COLOR_DIFF = "#1A0350"
PREDICTION = "#BAA6EFFF"

INDIGO = "#1F135D"
CYAN = "#88ccee"
TEAL = "#44aa99"
GREEN = "#117733"
OLIVE = "#999933"
SAND = "#ddcc77"            # light: prefer for fills / markers, not thin lines
ROSE = "#cc6677"
WINE = "#882255"            # 9th muted colour (not in the reference image)
PURPLE = "#aa4499"
LIGHT_PURPLE = "#BAA6EFFF"
PALE_GREY = "#dddddd"       # Tol's colour for missing / bad data
BRIGHT_ORANGE = "#E69F00"
# ==================================================================
#                          UTILS
# ==================================================================

def _register(name, colors):
    cm = LinearSegmentedColormap.from_list(name, colors, N=256)
    if name not in colormaps:
        colormaps.register(cm, name=name)
    return cm

_register("main_cmap", [CONSENSUS, CONTROL_MEAN, CONTROL_GMEAN, CONTROL, CONSENSUS_FIX])
MAIN_CMAP = "main_cmap"
CATEGORICAL = [INDIGO, CYAN, TEAL, GREEN, OLIVE, SAND, ROSE, WINE, PURPLE]

def get_cmap(name=MAIN_CMAP):
    """Return a matplotlib Colormap object by name (default: tol_seq)."""
    return colormaps[name] if isinstance(name, str) else name


def at(x, cmap=MAIN_CMAP):
    """Hex colour of ``cmap`` at the float position ``x`` in [0, 1].

    Note: always converts to float, because matplotlib treats an *int* input
    as a LUT index (``cmap(1)`` is NOT the end of the map).
    """
    return mcolors.to_hex(get_cmap(cmap)(float(x)))


def sample(n, cmap=MAIN_CMAP, start=0.0, stop=1.0, endpoint=False):
    """``n`` RGBA colours sampled evenly from ``cmap``.

    With the defaults this returns exactly ``[cmap(i/n) for i in range(n)]``,
    i.e. the same colours as the old ``colormaps[name](i/n)`` idiom.
    """
    cm = get_cmap(cmap)
    if n <= 0:
        return []
    denom = (n - 1) if (endpoint and n > 1) else n
    if start == 0.0 and stop == 1.0:
        return [cm(i / denom) for i in range(n)]
    return [cm(start + (stop - start) * i / denom) for i in range(n)]


def continuous(value, vmin=0.0, vmax=1.0, cmap=MAIN_CMAP, eps=0.0):
    """Colour for ``value`` after linear normalisation to [vmin, vmax].

    ``continuous(c, cmin, cmax, eps=1e-12)`` reproduces the old
    ``cmap((c - cmin) / (cmax - cmin + 1e-12))`` exactly.
    """
    cm = get_cmap(cmap)
    if eps:
        return cm((value - vmin) / (vmax - vmin + eps))
    return cm((value - vmin) / (vmax - vmin))


def discrete_cmap(n_or_colors, cmap=MAIN_CMAP, **sample_kwargs):
    """ListedColormap from an explicit colour list, or from ``n`` samples of ``cmap``."""
    if isinstance(n_or_colors, int):
        return ListedColormap(sample(n_or_colors, cmap=cmap, **sample_kwargs))
    return ListedColormap(list(n_or_colors))


def boundary_cmap(bounds, n_or_colors=None, cmap=MAIN_CMAP, **sample_kwargs):
    """(ListedColormap, BoundaryNorm) pair for binned colouring."""
    if n_or_colors is None:
        n_or_colors = len(bounds) - 1
    lc = discrete_cmap(n_or_colors, cmap=cmap, **sample_kwargs)
    return lc, BoundaryNorm(bounds, lc.N)


def scalar_mappable(vmin=None, vmax=None, cmap=MAIN_CMAP, norm=None):
    """ScalarMappable for colourbars (no ``set_array`` call, like the original code)."""
    if norm is None and (vmin is not None or vmax is not None):
        norm = Normalize(vmin=vmin, vmax=vmax)
    return ScalarMappable(cmap=get_cmap(cmap), norm=norm)


def domain_color(c, cmin, cmax, eps=1e-12):
    """Colour of a domain with mean copying probability ``c``."""
    return continuous(c, cmin, cmax, cmap=MAIN_CMAP, eps=eps)


def make_color_darker(color, factor=0.7):
    """
    Darken a matplotlib color by multiplying RGB by factor in (0,1].
    """
    rgb = np.array(mcolors.to_rgb(color))
    darker_rgb = tuple(np.clip(rgb * factor, 0, 1))
    return mcolors.to_hex(darker_rgb)  # return string


def _s(x):
    return at(x, MAIN_CMAP)


def categorical(i):
    """i-th categorical colour, cycling past the end of CATEGORICAL."""
    return CATEGORICAL[i % len(CATEGORICAL)]

def show_palette():
    """Quick visual check of all named colours (returns the figure)."""
    import matplotlib.pyplot as plt
    names = [k for k, v in globals().items()
             if k.isupper() and isinstance(v, str) and v.startswith("#")]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(names) + 1))
    for i, k in enumerate(names):
        ax.barh(i, 1, color=globals()[k])
        ax.text(1.02, i, f"{k}  {globals()[k]}", va="center", fontsize=8)
    ax.set_yticks([]); ax.set_xticks([]); ax.set_xlim(0, 2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return fig

# ----------------------------------------------------------------------------
# FINAL
# ---------------------------------------------------------------------------

EXPERIMENT = {'Consensus': CONSENSUS, 
              'Control': CONTROL, 
              'Most recent': 'purple', 
              'Most confident': 'royalblue', 
              'Simulation' : 'olivedrab'}