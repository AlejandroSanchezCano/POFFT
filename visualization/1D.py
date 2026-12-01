"""
===============================================================================
Title:      Figure 1D
Outline:    Chord diagram of interactions between protein families.
Author:     Alejandro Sánchez Cano
Date:       30/11/2026
===============================================================================
"""

# Built-in modules
import os
import re
import math

# Third-party modules
import openchord
import numpy as np
import pandas as pd
from tqdm import tqdm

# Custom modules
from misc import paths
from misc import config
from entity.collection import ProteinPairCollection

###############################################################################
#######                           LOAD DATA                             #######
###############################################################################

# Load protein pairs
protein_path = paths.COLLECTIONS / 'families.prot'
file_path = paths.COLLECTIONS / 'families.pair'
collection = ProteinPairCollection(
    file_path=file_path,
    proteins=protein_path,
)

###############################################################################
#######                         ARRANGE DATA                            #######
###############################################################################

# Empty dictionary
data = {
    family: [0] * (len(config.FAMILIES) + 1)
    for family in config.FAMILIES
}

# Count interactions
for pair in tqdm(collection.pairs):

    # Only positives
    if not pair.bind:
        continue

    # Other
    if pair.p1.family not in config.FAMILIES:
        data[pair.p2.family][-1] += 1
        continue
    if pair.p2.family not in config.FAMILIES:
        data[pair.p1.family][-1] += 1
        continue

    # Same family
    if pair.p1.family == pair.p2.family:
        which = config.FAMILIES.index(pair.p1.family)
        data[pair.p1.family][which] += 1
        continue

    # Different families
    which1 = config.FAMILIES.index(pair.p1.family)
    which2 = config.FAMILIES.index(pair.p2.family)
    data[pair.p1.family][which2] += 1
    data[pair.p2.family][which1] += 1

# Convert to (upper triangular) adjacency matrix
matrix = np.array(list(data.values()))
matrix = pd.DataFrame(
    matrix,
    index=list(data.keys()),
    columns=list(data.keys()) + ['Other']
)
matrix.loc['Other'] = matrix['Other']
matrix.at['Other', 'Other'] = 0
upper = matrix.where(
    np.triu(np.ones(matrix.shape, dtype=bool)), 
    0
)

###############################################################################
#######                         PLOT DATA                               #######
###############################################################################

# Add elements on svg

def ticks(
    fig, 
    in_path, 
    out_path, 
    interval, 
    label_every=2,
    tick_len=5, 
    font_size=10, 
    font_family="Arial",
    label_div=1, 
    suffix="", 
    label_shift=22
    ):
    """Add scale ticks to an openchord SVG.
    Geometry (read from openchord's SVG): centre (0,0), angle 0 at 3 o'clock,
    increasing counter-clockwise on screen: x = r*cos(a), y = -r*sin(a).
    Arcs span radius -> radius*(1+arc_thickness).
    label_shift pushes the category labels outward to make room for tick labels."""
    r = fig.radius * (1 + fig.arc_thickness)
    parts = ['<g id="ocd-ticks" stroke="black" stroke-width="0.7" fill="black">']
    for (a0, a1), total in zip(fig.ideogram_ends, fig.row_sum):
        k = (a1 - a0) / total
        n, v = 0, 0.0
        while v <= total + 1e-9:
            a = a0 + v * k + fig.rotation
            c, s = math.cos(a), math.sin(a)
            parts.append(f'<line x1="{r*c:.2f}" y1="{-r*s:.2f}" '
                         f'x2="{(r+tick_len)*c:.2f}" y2="{-(r+tick_len)*s:.2f}"/>')
            if n % label_every == 0:
                deg = math.degrees(a)
                rl = r + tick_len + 2
                if c >= 0:
                    x, anchor, rot = rl, "start", -deg
                else:
                    x, anchor, rot = -rl, "end", 180 - deg
                parts.append(
                    f'<text x="{x:.2f}" y="0" font-size="{font_size}" font-family="{font_family}" '
                    f'text-anchor="{anchor}" dominant-baseline="middle" stroke="none" '
                    f'transform="rotate({rot:.3f})">{v/label_div:g}{suffix}</text>')
            v += interval; n += 1
    parts.append('</g>')

    svg = open(in_path, encoding="utf-8").read()
    svg = re.sub(r'<g id="ocd-ticks".*?</g>\n?', '', svg, flags=re.S)  # remove earlier attempt
    def shift(m):                                                       # push category labels out
        x = float(m.group(1)); x += label_shift if x > 0 else -label_shift
        return f'<text x="{x}" y="0"'
    svg = re.sub(r'<text x="(-?[\d.]+)" y="0"(?= font-size="10")', shift, svg)
    svg = svg.replace("</svg>", "\n".join(parts) + "\n</svg>")
    open(out_path, "w", encoding="utf-8").write(svg)

def edges(
    svg_path, 
    out_path=None, 
    color="black", 
    width=0.8
):
    """Draw an outline around the group arcs (the curved 'rectangles'),
    not the ribbons. Arcs are the <path> elements without Bézier ('C') commands."""
    svg = open(svg_path, encoding="utf-8").read()

    def add_stroke(m):
        tag = m.group(0)
        d = re.search(r'd="([^"]*)"', tag).group(1)
        if "C" in d or "stroke=" in tag:      # ribbon, or already outlined
            return tag
        return tag.replace(
            "<path ",
            f'<path stroke="{color}" stroke-width="{width}" stroke-linejoin="round" ', 1)

    svg = re.sub(r"<path [^>]*>", add_stroke, svg)
    open(out_path or svg_path, "w", encoding="utf-8").write(svg)

# Chord plot
fig = openchord.Chord(
    matrix.iloc[:-1, :-1], 
    matrix.columns[:-1]
)
fig.colormap = [
    '#009DCC', # blue
    '#E6CD2B', # yellow
    '#981914', # red
    '#70558C'  # purple
]
fig.gap_size = 0.1
fig.padding = 100
fig.font_family = "Arial"
fig.text_position = 1
fig.save_svg(paths.PLOTS / "chord.svg")
ticks(fig, paths.PLOTS / "chord.svg", paths.PLOTS / "1D.svg", interval=50)
edges(paths.PLOTS / "1D.svg")    

# Remove the intermediate file
os.remove(paths.PLOTS / "chord.svg")