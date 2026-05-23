# Figure style guide

The "standard" plotting style for this project, distilled from `figure2.ipynb`
(in particular its final 6-panel figure). When asked to make a figure in the
**standard style**, use this as the baseline.

## Setup

```python
import matplotlib.pyplot as plt

from fonts import barlow                       # registers the Barlow Condensed font
color_list = ["#8BCED0", "#EDA48C", "#C0979C", "#777271", "#084C61", "#F9DC5C"]
lb = "#424242"                                 # "light black" — all text/spines/ticks
```

- Font family is **Barlow Condensed**. Locally it is registered by `from fonts import barlow`
  (`figure2.ipynb` instead hard-codes a collaborator's font path via `font_manager` —
  do **not** copy that; use the `fonts` module).
- `lb = "#424242"` is a dark grey used for *every* text element, spine, tick, and
  reference line — never pure black.

## Color palette

| Index | Hex       | Swatch role |
|-------|-----------|-------------|
| `color_list[0]` | `#8BCED0` | light teal |
| `color_list[1]` | `#EDA48C` | salmon |
| `color_list[2]` | `#C0979C` | dusty rose |
| `color_list[3]` | `#777271` | grey |
| `color_list[4]` | `#084C61` | dark navy |
| `color_list[5]` | `#F9DC5C` | yellow |

Conventions:
- **"Data" → dark / near-black (`lb`).** Observed data, ground truth, or the
  empirical reference is drawn in `lb` (`#424242`). This is the general rule
  across figures.
- **`color_list` is the accent palette** for model/method outputs, prediction
  bands, and categorical series — pick colors per figure for contrast and meaning.
- There is **no fixed color-to-quantity mapping.** In `figure2.ipynb` PGF curves
  happened to always be `color_list[4]` and simulations a light color, but that
  was figure-specific — do *not* treat it as a default.
- **Reference lines, text, spines, ticks → `lb`.**

## Axis styling (apply to every `ax`)

```python
ax.set_xlabel(label, color=lb, fontsize=FS)
ax.set_ylabel(label, color=lb, fontsize=FS)
ax.tick_params(axis='x', color=lb, labelcolor=lb, labelsize=FS)
ax.tick_params(axis='y', color=lb, labelcolor=lb, labelsize=FS)
ax.spines['bottom'].set_color(lb)
ax.spines['left'].set_color(lb)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
```

- `FS = 14` for standalone single-panel figures; `FS = 10` for multi-panel figures.
- Top and right spines are always removed.
- Legends are **smaller than the body text**: `fontsize=8` in multi-panel figures.
  Use `labelcolor=lb`. Standalone figures use `frameon=False`; tight multi-panel
  figures use `frameon=True` (often `loc='upper center', ncol=2`).
- Always finish with `plt.tight_layout()`. For a noticeable gap between columns,
  pass `w_pad` (e.g. `fig.tight_layout(w_pad=3)`).

## Panel labels

- A **bold lowercase letter** — `a`, `b`, `c` — at the top-left of each panel,
  no parentheses. **Only the letter is bold**; an optional descriptor next to it
  (e.g. `daily cases`) stays regular weight.
- matplotlib can't mix font weights within one `set_title`, so use the
  `panel_label` helper below — an `offsetbox.HPacker` of two `TextArea`s. This
  keeps the Barlow font (mathtext `\bf` would not).
- Note: in `figure2.ipynb` the `a/b/c` labels were added **post-export in a vector
  editor**, not in the notebook. For new figures, add them in-code with `panel_label`.

## Figure sizes

- **Width: `7`** — the standard for this project (full text-column width).
- **Height: scales with the number of rows.** It is not fixed — pick it from the
  row count and aspect: roughly `~2.5` for a single row, `~5` for two rows.
  Adjust for content rather than forcing a value.

Examples: a single-row composite is `figsize=(7, 2.5)`; the 2×3 composite is
`figsize=(7, 5)`.

Composite grids use `gridspec_kw={'height_ratios': [...]}` when rows carry
different content (e.g. `[1, 2]` for a time-series row over a distribution row).

## Plot-type recipes

**Trajectory ensemble** — many faint lines:
```python
for traj in trajectories:                       # ~1000 trajectories
    ax.plot(t, traj, alpha=0.05, color=color_list[i])
```

**Histogram + PGF overlay:**
```python
ax.hist(sample, density=True, bins=N, color=color_list[i], label='Simulation')
ax.plot(k, pk, color=color_list[4], label='PGF')
```

**Reference line** (e.g. observation time):
```python
ax.vlines(x=t0, ymin=0, ymax=ymax, color=lb, linestyle='dashed')
```

**Joint distribution panel** (bottom-right of the 6-panel figure):
- Nested `GridSpecFromSubplotSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4],
  hspace=0.05, wspace=0.05)` — main axis plus top/right marginals.
- Main axis: simulation `scatter(..., color=color_list[0], alpha=0.3, s=5)` with a
  PGF `contour(..., colors=color_list[4], levels=8, alpha=0.7, linewidths=1.5)` overlay.
- Marginal axes: simulation `hist(..., color=color_list[0], alpha=0.7)` + PGF line in
  `color_list[4]`; hide inner tick labels, `MaxNLocator(1)`, drop the first tick label.
- Legend built manually with `Line2D` proxies (marker proxy for simulation, line
  proxy for PGF).

## Saving

```python
plt.savefig('./figures/figureN-name.pdf', format='PDF')
```

PDF vector output into `./figures/`, named `figureN-<description>.pdf`.

## Reusable helper

```python
def style_axis(ax, fs=10):
    """Apply the project's standard axis styling."""
    ax.tick_params(axis='x', color=lb, labelcolor=lb, labelsize=fs)
    ax.tick_params(axis='y', color=lb, labelcolor=lb, labelsize=fs)
    ax.spines['bottom'].set_color(lb)
    ax.spines['left'].set_color(lb)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.xaxis.label.set_color(lb)
    ax.yaxis.label.set_color(lb)
    ax.xaxis.label.set_fontsize(fs)
    ax.yaxis.label.set_fontsize(fs)


from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox

def panel_label(ax, letter, descriptor='', fs=10):
    """Top-left panel label: bold letter only, optional regular-weight descriptor."""
    parts = [TextArea(letter,
                      textprops=dict(color=lb, fontsize=fs, fontweight='bold'))]
    if descriptor:
        parts.append(TextArea('   ' + descriptor,
                              textprops=dict(color=lb, fontsize=fs, fontweight='normal')))
    box = HPacker(children=parts, align='baseline', pad=0, sep=0)
    ax.add_artist(AnnotationBbox(box, (0, 1.02), xycoords='axes fraction',
                                 box_alignment=(0, 0), frameon=False, pad=0))
```
