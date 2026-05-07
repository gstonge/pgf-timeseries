"""Register bundled fonts and set project matplotlib defaults.

Usage:
    from fonts import fonts
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib import font_manager

_FONTS_DIR = Path(__file__).resolve().parent / "Barlow_Condensed"

for _font_file in font_manager.findSystemFonts(fontpaths=[str(_FONTS_DIR)]):
    font_manager.fontManager.addfont(_font_file)

plt.rcParams["font.family"] = "Barlow Condensed"
