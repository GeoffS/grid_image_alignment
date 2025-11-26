#!/usr/bin/env python3
"""
Find grid intersection points in an image.

Algorithm overview:
- Load image and convert to grayscale
- Adaptive threshold and invert for line extraction
- Extract horizontal and vertical lines using morphological operations
- Compute intersections with bitwise AND
- Find connected components in intersections and return centroids

Usage:
  python -m src.find_grid_intersections path/to/image.jpg --out-csv intersections.csv --visualize out.png

"""
import argparse
import csv
import os
from typing import List, Tuple

import cv2
import numpy as np


def detect_grid_intersections(img: np.ndarray, debug: bool = False) -> List[Tuple[int, int]]:
    """Detect approximate grid intersection coordinates in image.

    Returns list of (x, y) integer coordinates in image pixel space.
    """
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # Smooth and adaptive threshold
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 15, 10)

    h, w = thresh.shape

    # Create kernels relative to image size
    horiz_size = max(10, w // 20)
    vert_size = max(10, h // 20)

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_size, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_size))

    # Extract horizontal lines
    horiz = cv2.erode(thresh, horiz_kernel, iterations=1)
    horiz = cv2.dilate(horiz, horiz_kernel, iterations=1)

    # Extract vertical lines
    vert = cv2.erode(thresh, vert_kernel, iterations=1)
    vert = cv2.dilate(vert, vert_kernel, iterations=1)

    # Intersections are where both horizontal and vertical lines overlap
    inter = cv2.bitwise_and(horiz, vert)

    # Clean small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inter = cv2.morphologyEx(inter, cv2.MORPH_OPEN, kernel)

    # Connected components to get centroids
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(inter, connectivity=8)

    points = []
    for i in range(1, num_labels):
        x, y, wbox, hbox, area = stats[i]
        cx, cy = centroids[i]
        # Filter tiny components
        if area < 5:
            continue
        points.append((int(round(cx)), int(round(cy))))

    # Optionally sort points by y then x (row-major)
    points = sorted(points, key=lambda p: (p[1], p[0]))

    if debug:
        print(f"Detected {len(points)} intersections")

    return points


def draw_points(img: np.ndarray, points: List[Tuple[int, int]], radius: int = 6) -> np.ndarray:
    out = img.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    for (x, y) in points:
        cv2.circle(out, (x, y), radius, (0, 0, 255), -1)
    return out


def save_csv(path: str, points: List[Tuple[int, int]]):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        for x, y in points:
            writer.writerow([x, y])


def main():
    p = argparse.ArgumentParser(description="Find grid intersections in an image")
    p.add_argument("image", help="Path to input image (jpg/png)")
    p.add_argument("--out-csv", help="Write intersections to CSV")
    p.add_argument("--visualize", help="Save visualization image with points overlaid")
    p.add_argument("--debug", action="store_true", help="Print debug info")
    args = p.parse_args()

    if not os.path.isfile(args.image):
        raise SystemExit(f"Image not found: {args.image}")

    img = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Failed to read image: {args.image}")

    points = detect_grid_intersections(img, debug=args.debug)

    if args.out_csv:
        save_csv(args.out_csv, points)
        if args.debug:
            print(f"Saved CSV to {args.out_csv}")

    if args.visualize:
        vis = draw_points(img, points)
        # imwrite can't handle unicode paths on Windows via normal API; use imencode + tofile
        ext = os.path.splitext(args.visualize)[1].lower()
        ok, buf = cv2.imencode(ext if ext else ".png", vis)
        if not ok:
            raise SystemExit("Failed to encode visualization image")
        buf.tofile(args.visualize)
        if args.debug:
            print(f"Saved visualization to {args.visualize}")

    # Print points to stdout as simple list
    for x, y in points:
        print(f"{x},{y}")


if __name__ == "__main__":
    main()
