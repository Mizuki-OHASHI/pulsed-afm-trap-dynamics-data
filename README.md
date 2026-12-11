# Mizuki-OHASHI/pulsed-afm-trap-dynamics-data

Data and code for *Pulsed atomic force microscopy-based method for evaluating capture relaxation times of semiconductor interface traps*.

## Data

| Path | Description |
| --- | --- |
| `data/raw` | Raw measurements acquired with Nanonis. Only the local file paths in the `SCAN_FILE` and `NanonisMain>Session Path` fields of the SXM headers were removed. |
| `data/annotations` | Manually annotated ring centers and elliptical outlines. |
| `data/derived` | Processed data used to generate the figures. |

## Reproducing the figures

From the repository root, install the dependencies using `uv`:

```sh
uv sync --locked
```

Regenerate Figs. 2–4 of the main text from the included processed data:

```sh
uv run -m scripts.plot_scans                  # Fig. 2
uv run -m scripts.plot_width_sweep            # Fig. 3
uv run -m scripts.plot_capture_time_distance  # Fig. 4
```

The figures are saved in `outputs/` as PNG, PDF, and EPS files.
