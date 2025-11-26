#!/usr/bin/env python3
"""
Structure detected intersection points into a regular grid (row, col).

Reads a CSV of `x,y` points (header optional), clusters them into rows by Y coordinate,
then determines column centers and assigns column indices. Outputs `row,col,x,y` CSV.

Usage:
  python -m src.structure_grid --in intersections.csv --out intersections_grid.csv

"""
import argparse
import csv
import math
from statistics import median
from typing import List, Tuple


def read_points(path: str) -> List[Tuple[int, int]]:
    pts = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        # Try to detect if header contains non-numeric
        try:
            float(header[0])
            # header was actually data
            pts.append((int(round(float(header[0]))), int(round(float(header[1])))))
        except Exception:
            # header not numeric, continue
            pass
        for row in reader:
            if not row:
                continue
            try:
                x = float(row[0])
                y = float(row[1])
                pts.append((int(round(x)), int(round(y))))
            except Exception:
                continue
    return pts


def cluster_1d(values: List[int], factor: float = 1.5, min_thresh: int = 10) -> List[List[int]]:
    """Simple 1D clustering by consecutive gaps.

    values must be sorted. Groups values into lists where consecutive gaps <= threshold.
    Threshold = max(min_thresh, median_gap * factor)
    """
    if not values:
        return []
    if len(values) == 1:
        return [[values[0]]]
    gaps = [j - i for i, j in zip(values[:-1], values[1:]) if j - i > 0]
    if not gaps:
        thresh = min_thresh
    else:
        med = median(gaps)
        thresh = max(min_thresh, med * factor)

    groups = []
    cur = [values[0]]
    for v_prev, v in zip(values[:-1], values[1:]):
        if v - v_prev <= thresh:
            cur.append(v)
        else:
            groups.append(cur)
            cur = [v]
    groups.append(cur)
    return groups


def group_rows(points: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    # Sort by Y then X
    pts = sorted(points, key=lambda p: (p[1], p[0]))
    ys = [y for _, y in pts]
    y_groups = cluster_1d(ys, factor=1.5, min_thresh=8)

    rows: List[List[Tuple[int, int]]] = []
    idx = 0
    for g in y_groups:
        count = len(g)
        row_pts = pts[idx: idx + count]
        rows.append(sorted(row_pts, key=lambda p: p[0]))
        idx += count
    return rows


def determine_global_columns(rows: List[List[Tuple[int, int]]]) -> List[float]:
    # Collect all x centroids from every row's local column clusters
    all_x = []
    for row in rows:
        xs = [x for x, _ in row]
        if not xs:
            continue
        x_groups = cluster_1d(xs, factor=1.2, min_thresh=8)
        for g in x_groups:
            all_x.append(median(g))

    if not all_x:
        return []

    all_x_sorted = sorted(all_x)
    # Now cluster these to get global column centers
    col_groups = cluster_1d(all_x_sorted, factor=1.0, min_thresh=8)
    centers = [sum(g) / len(g) for g in col_groups]
    return centers


def assign_grid(rows: List[List[Tuple[int, int]]], col_centers: List[float], max_assign_dist: float = 40.0):
    assignments = []  # list of (row_idx, col_idx, x, y)
    for r_idx, row in enumerate(rows):
        for x, y in row:
            # find nearest column center
            if not col_centers:
                col = 0
            else:
                dists = [abs(x - c) for c in col_centers]
                col = int(min(range(len(dists)), key=lambda i: dists[i]))
                if dists[col] > max_assign_dist:
                    # if too far, mark as -1 (unassigned) by skipping
                    col = -1
            assignments.append((r_idx, col, x, y))
    return assignments


def write_structured(path: str, assignments: List[Tuple[int, int, int, int]]):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "x", "y"])
        for r, c, x, y in assignments:
            writer.writerow([r, c, x, y])


def main():
    p = argparse.ArgumentParser(description="Structure grid points into row/col")
    p.add_argument("--in", dest="infile", required=True, help="Input CSV with x,y")
    p.add_argument("--out", dest="outfile", default="intersections_grid.csv", help="Output structured CSV")
    args = p.parse_args()

    pts = read_points(args.infile)
    if not pts:
        raise SystemExit("No points read from input")

    rows = group_rows(pts)
    col_centers = determine_global_columns(rows)
    # set max assign distance based on median column spacing if available
    if len(col_centers) >= 2:
        spacings = [abs(b - a) for a, b in zip(col_centers[:-1], col_centers[1:])]
        med_spacing = median(spacings)
        max_assign = max(20.0, med_spacing * 0.4)
    else:
        max_assign = 40.0

    assignments = assign_grid(rows, col_centers, max_assign_dist=max_assign)
    write_structured(args.outfile, assignments)
    print(f"Wrote structured grid to {args.outfile}")


if __name__ == "__main__":
    main()
