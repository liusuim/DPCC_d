# -*- coding: utf-8 -*-
"""
Tunnel geometry estimation and ROI extraction logic.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from typing import Dict, Tuple, Optional, List
from .utils import imread_safe, to_python_types

def estimate_tunnel_geometry_auto(gray: np.ndarray) -> Dict[str, int]:

    h, w = gray.shape
    if h < 10 or w < 10:
        return {
            'arch_peak_y': int(h * 0.25),
            'floor_y': int(h * 0.92),
            'shoulder_y': int(h * 0.35),
            'width_px': w
        }

    # Arch peak detection (top 40%)
    top_roi = gray[:int(h * 0.4), :]
    edges_top = cv2.Canny(top_roi, 80, 180)
    grad_y = cv2.Sobel(edges_top, cv2.CV_64F, 0, 1, ksize=3)
    curvature = np.abs(cv2.Sobel(grad_y, cv2.CV_64F, 1, 0, ksize=3))
    row_curv = np.mean(curvature, axis=1)
    row_curv_smooth = savgol_filter(row_curv, window_length=9, polyorder=2)
    peaks, _ = find_peaks(row_curv_smooth, height=np.percentile(row_curv_smooth, 70))
    arch_peak_y = int(peaks[0]) if len(peaks) > 0 else int(h * 0.25)

    # Floor detection (bottom 20%)
    bottom_roi = gray[int(h * 0.8):, :]
    grad_y_bot = cv2.Sobel(bottom_roi, cv2.CV_64F, 0, 1, ksize=3)
    avg_grad = np.mean(np.abs(grad_y_bot), axis=1)
    low_grad = avg_grad < np.percentile(avg_grad, 30)
    runs = np.diff(np.concatenate([[0], low_grad.astype(int), [0]]))
    starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
    lengths = ends - starts
    if len(lengths) > 0:
        best_idx = np.argmax(lengths)
        floor_y = int(h * 0.8) + starts[best_idx]
    else:
        floor_y = int(h * 0.92)

    # Edge density for shoulder line
    edges = cv2.Canny(gray, 80, 180)
    left_edge_density, right_edge_density = [], []
    for y in range(h):
        left_slice = edges[y, :int(w * 0.3)]
        right_slice = edges[y, int(w * 0.7):]
        left_edge_density.append(np.mean(left_slice))
        right_edge_density.append(np.mean(right_slice))

    d_left, d_right = np.gradient(left_edge_density), np.gradient(right_edge_density)
    shoulder_candidates = []
    for i in range(1, h - 1):
        if d_left[i] > 0 and d_left[i - 1] <= 0:
            shoulder_candidates.append(i)
        if d_right[i] > 0 and d_right[i - 1] <= 0:
            shoulder_candidates.append(i)

    shoulder_y = int(np.median(shoulder_candidates)) if shoulder_candidates else int(h * 0.35)

    # Ground width estimation
    ground_mask = np.zeros((h, w), dtype=np.uint8)
    ground_mask[floor_y:, :] = 255
    ground_mask[:arch_peak_y, :] = 0
    ground_row = ground_mask[floor_y, :]
    diff = np.diff(np.concatenate([[0], ground_row, [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    widths = ends - starts
    width_px = int(np.max(widths)) if len(widths) > 0 else w

    return {
        'arch_peak_y': arch_peak_y,
        'floor_y': floor_y,
        'shoulder_y': shoulder_y,
        'width_px': width_px
    }


def estimate_wall_center_line_from_seg(seg: np.ndarray, geo: Dict[str, int]) -> Tuple[int, int]:

    h, w = seg.shape
    y_min, y_max = max(0, geo['shoulder_y']), min(h, geo['floor_y'] + 1)
    wall_mask = (seg[y_min:y_max] == 2).astype(np.uint8)  # wall label = 2
    left_x, right_x = [], []
    for y in range(wall_mask.shape[0]):
        cols = np.where(wall_mask[y])[0]
        if len(cols) >= 2:
            left_x.append(cols[0])
            right_x.append(cols[-1])
    if left_x and right_x:
        x_left = int(np.median(left_x))
        x_right = int(np.median(right_x))
        if x_right - x_left < w * 0.2:
            x_left = int(w * 0.15)
            x_right = int(w * 0.85)
    else:
        x_left = int(w * 0.15)
        x_right = int(w * 0.85)
    return x_left, x_right


def extract_ground_from_seg(seg: np.ndarray, geo: Dict[str, int]) -> Tuple[np.ndarray, Tuple[int, int]]:

    h, w = seg.shape
    x_left, x_right = estimate_wall_center_line_from_seg(seg, geo)
    y_min, y_max = max(0, geo['shoulder_y']), min(h, geo['floor_y'] + 1)
    x_min, x_max = max(0, x_left), min(w, x_right)
    ground_raw = (seg == 1).astype(np.uint8)  # GROUND_LABEL = 1
    ground_mask = np.zeros((h, w), dtype=np.uint8)
    ground_mask[y_min:y_max, x_min:x_max] = ground_raw[y_min:y_max, x_min:x_max]
    return ground_mask, (x_left, x_right)


def extract_roi_from_image_and_seg(
    image: np.ndarray,
    seg_image: Optional[np.ndarray] = None
) -> Tuple[Optional[np.ndarray], Dict]:

    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    geo = estimate_tunnel_geometry_auto(gray)

    wall_center = (int(w * 0.15), int(w * 0.85))
    if seg_image is not None:
        if seg_image.ndim == 3:
            if seg_image.shape[2] == 3:
                seg_image = seg_color_to_label(seg_image)
            else:
                seg_image = seg_image[:, :, 0].astype(np.uint8)
        if seg_image.dtype != np.uint8:
            seg_image = seg_image.astype(np.uint8)
        if seg_image.shape != (h, w):
            seg_image = cv2.resize(seg_image, (w, h), interpolation=cv2.INTER_NEAREST)
        _, wall_center = extract_ground_from_seg(seg_image, geo)

    y_min, y_max = max(0, geo['shoulder_y']), min(h, geo['floor_y'] + 1)
    x_min, x_max = max(0, wall_center[0]), min(w, wall_center[1])

    if y_max <= y_min or x_max <= x_min:
        return None, {
            'y_min': y_min, 'y_max': y_max,
            'x_min': x_min, 'x_max': x_max,
            'valid': False
        }

    roi = image[y_min:y_max, x_min:x_max].copy()
    return roi, {
        'y_min': y_min, 'y_max': y_max,
        'x_min': x_min, 'x_max': x_max,
        'valid': True,
        'geo': geo,
        'wall_center': wall_center
    }