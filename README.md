# Grid Intersection Finder

This repository contains a small script to detect grid intersection coordinates in an image (useful when a grid is partially obscured).

Files added:
- `src/find_grid_intersections.py` — CLI script that detects grid intersections and optionally saves a CSV and visualization.
- `requirements.txt` — minimal Python dependencies.

Quick start (PowerShell):

1. Create and activate a virtual environment (optional but recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the script on your image (replace the path):

```powershell
python -m src.find_grid_intersections C:\path\to\20251118_192403.jpg --out-csv intersections.csv --visualize vis.png --debug
```

Output:
- `intersections.csv` — CSV with columns `x,y` listing detected intersections.
- `vis.png` — visualization image with detected points overlaid.

Notes:
- The method uses morphological extraction of horizontal and vertical lines and finds overlaps. It's robust to some occlusion but may need parameter tuning for very noisy images or very fine/coarse grids. If you want, I can add automatic grid refinement (row/column clustering) or a GUI to pick points.
# grid_image_alignment
Program to identify the points on a partially obscured grid in an image and then generate the transformation necessary to map points on the image into the grid coordinates.
