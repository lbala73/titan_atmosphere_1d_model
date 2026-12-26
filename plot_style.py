"""
Shared publication-grade Matplotlib styles for Titan radiative transfer figures.

Three authentic astronomy / planetary-science house styles:
    - "psj"        : The Planetary Science Journal / ApJ / Icarus (STIX serif, closed 4-sided frame, inward ticks)
    - "nature"     : Nature / Nature Communications / IAU Poster (Arial sans, open top/right, outward ticks)
    - "aa_minimal" : Modern minimalist editorial (clean sans, slate-grey closed frame, restrained single-accent palette)
"""

import matplotlib.pyplot as plt

PALETTES = {
    # Paul Tol muted qualitative palette (colorblind-safe, classic journal look)
    "psj": {
        "primary": "#332288",      # deep indigo
        "secondary": "#44AA99",    # muted teal
        "tertiary": "#882255",     # wine
        "fill": "#88CCEE",         # soft cyan
        "accent": "#AA4499",       # muted purple
        "alert": "#CC6677",        # muted rose-red
        "ice": "#117733",          # forest green
        "ink": "#111111",
        "muted": "#555555",
    },
    # Okabe-Ito / Nature Communications palette
    "nature": {
        "primary": "#0072B2",      # Nature blue
        "secondary": "#009E73",    # bluish green
        "tertiary": "#E69F00",     # ochre
        "fill": "#56B4E9",         # sky blue
        "accent": "#CC79A7",       # reddish purple
        "alert": "#D55E00",        # vermilion
        "ice": "#0072B2",
        "ink": "#1a1a1a",
        "muted": "#5a5a5a",
    },
    # Minimalist slate + single vermilion accent (clean for posters & A&A)
    "aa_minimal": {
        "primary": "#1f2937",      # charcoal slate
        "secondary": "#475569",    # medium slate
        "tertiary": "#94a3b8",     # cool grey
        "fill": "#94a3b8",
        "accent": "#334155",
        "alert": "#b91c1c",        # single editorial crimson accent
        "ice": "#0369a1",          # restrained steel blue
        "ink": "#111827",
        "muted": "#64748b",
    },
}


def apply_style(name: str = "psj", context: str = "paper") -> dict[str, str]:
    """Apply a named astronomy journal style to matplotlib.rcParams and return its palette."""
    if name not in PALETTES:
        raise ValueError(f"Unknown style {name!r}; choose from {list(PALETTES)}")

    scale = 1.25 if context == "poster" else 1.0
    plt.rcdefaults()

    if name == "psj":
        plt.rcParams.update({
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.5 * scale,
            "axes.labelsize": 11.0 * scale,
            "axes.titlesize": 11.5 * scale,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#111111",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.minor.size": 2.5,
            "ytick.minor.size": 2.5,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "legend.frameon": False,
            "legend.fontsize": 9.0 * scale,
            "savefig.dpi": 300,
        })
    elif name == "nature":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 9.5 * scale,
            "axes.labelsize": 10.0 * scale,
            "axes.titlesize": 10.5 * scale,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#222222",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.14,
            "grid.linewidth": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.minor.visible": False,
            "ytick.minor.visible": False,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 8.5 * scale,
            "savefig.dpi": 300,
        })
    elif name == "aa_minimal":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 9.5 * scale,
            "axes.labelsize": 10.0 * scale,
            "axes.titlesize": 10.5 * scale,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#475569",
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.grid": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "legend.frameon": False,
            "legend.fontsize": 8.5 * scale,
            "savefig.dpi": 300,
        })

    return PALETTES[name]
