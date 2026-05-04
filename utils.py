# -*- coding: utf-8 -*-
"""
Standing region detection: identifies largest plausible standing area in ROI.
Supports both grayscale and BGR inputs.
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional, List
from .utils import to_python_types
from .geometry import estimate_tunnel_geometry_auto


def detect_standing_region_from_bgr(img: np.ndarray, geo: Dict[str, int]) -> Dict:
    """
    Unified entry point for standing region detection.

    Args:
        img: (H, W, 3) BGR or (H, W) grayscale
        geo: geometry dict (from estimate_tunnel_geometry_auto)

    Returns:
        dict with keys: 'mask', 'center', 'area', 'bbox', 'distance_map', 'coherence_map'
    """
    if img.ndim == 2:
        return _detect_from_grayscale(img, geo)
    elif img.ndim == 3 and img.shape[2] == 3:
        return _detect_from_bgr(img, geo)
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")


def _detect_from_grayscale(seg_gray: np.ndarray, geo: Dict[str, int]) -> Dict:
    """
    Grayscale-based standing region detection (e.g., from segmentation mask).
    """
    h, w = seg_gray.shape
    if h == 0 or w == 0:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32),
            'coherence_map': np.zeros((h, w), dtype=np.float32)
        }

    _, binary = cv2.threshold(seg_gray, 25, 255, cv2.THRESH_BINARY)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=3)

    num_labels, labels = cv2.connectedComponents(binary, connectivity=8)
    if num_labels <= 1:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32),
            'coherence_map': np.zeros((h, w), dtype=np.float32)
        }

    areas = np.bincount(labels.ravel())
    valid_areas = [(i, areas[i]) for i in range(1, num_labels) if areas[i] > 0]
    if not valid_areas:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32),
            'coherence_map': np.zeros((h, w), dtype=np.float32)
        }

    best_label, max_area = max(valid_areas, key=lambda x: x[1])
    mask = (labels == best_label).astype(np.uint8) * 255

    gray_roi = seg_gray.astype(np.float32)
    grad_x = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    mean = cv2.blur(gray_roi, (3, 3))
    sq_mean = cv2.blur(gray_roi ** 2, (3, 3))
    var = sq_mean - mean ** 2

    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_norm = dist / (dist.max() + 1e-6) if dist.max() > 0 else np.zeros_like(dist)

    score = (
            0.4 * (1.0 / (grad_mag + 1.0)) +
            0.4 * (1.0 / (var + 1.0)) +
            0.2 * dist_norm
    )
    score[mask == 0] = 0

    y, x = np.unravel_index(np.argmax(score), score.shape)
    center = (int(x), int(y)) if score[y, x] > 1e-3 and mask[y, x] > 0 else None

    ys, xs = np.where(mask > 0)
    bbox = (xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) > 0 else None

    return {
        'mask': mask,
        'center': center,
        'area': int(max_area),
        'bbox': bbox,
        'distance_map': dist,
        'coherence_map': score
    }


def _detect_from_bgr(roi_bgr: np.ndarray, geo: Dict[str, int]) -> Dict:
    """
    BGR-based standing region detection using HSV/LAB heuristics.
    """
    h, w = roi_bgr.shape[:2]
    if h < 10 or w < 10:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32)
        }

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)

    sat_mask = hsv[:, :, 1] < 60
    val_mask = (hsv[:, :, 2] > 40) & (hsv[:, :, 2] < 220)

    a_channel, b_channel = lab[:, :, 1], lab[:, :, 2]
    color_excl_mask = ((a_channel > 130) | (b_channel < 80)) & (hsv[:, :, 1] > 40)
    blue_red_mask = (np.abs(roi_bgr[:, :, 0] - roi_bgr[:, :, 2]) > 30) & (hsv[:, :, 1] > 50)
    excl_mask = color_excl_mask | blue_red_mask

    y_rel = np.arange(h)[:, None] / h
    floor_ratio = geo.get('floor_y', h) / h
    shoulder_ratio = geo.get('shoulder_y', 0) / h
    ground_y_mask = (y_rel >= shoulder_ratio * 0.85) & (y_rel <= floor_ratio * 1.05)

    standing_candidate = sat_mask & val_mask & (~excl_mask) & ground_y_mask
    standing_candidate = standing_candidate.astype(np.uint8) * 255

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 4))
    standing_candidate = cv2.morphologyEx(standing_candidate, cv2.MORPH_OPEN, kernel_open, iterations=2)
    standing_candidate = cv2.morphologyEx(standing_candidate, cv2.MORPH_CLOSE, kernel_close, iterations=3)

    num_labels, labels = cv2.connectedComponents(standing_candidate, connectivity=8)
    if num_labels <= 1:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32)
        }

    areas = np.bincount(labels.ravel())
    min_area = max(200, int(h * w * 0.001))
    candidates = []
    for i in range(1, num_labels):
        area = areas[i]
        if area < min_area:
            continue
        ys, xs = np.where(labels == i)
        x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
        width, height = x2 - x1 + 1, y2 - y1 + 1
        aspect = max(width, height) / min(width, height
        ") if min(width, height) > 0 else np.inf
        if aspect > 8 or width < w * 0.05 or height > h * 0.6:
            continue
        candidates.append({
            'label': i,
            'area': area,
            'bbox': (x1, y1, x2, y2),
            'mask': (labels == i).astype(np.uint8) * 255,
            'aspect': aspect
        })

    if not candidates:
        return {
            'mask': np.zeros((h, w), dtype=np.uint8),
            'center': None,
            'area': 0,
            'bbox': None,
            'distance_map': np.zeros((h, w), dtype=np.float32)
        }

    best = max(candidates, key=lambda c: (c['area'], -abs(c['aspect'] - 2.0)))
    mask = best['mask']
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(dist)
    center = (int(max_loc[0]), int(max_loc[1])) if max_val > 1.0 and mask[max_loc[1], max_loc[0]] > 0 else None

    return {
        'mask': mask,
        'center': center,
        'area': best['area'],
        'bbox': best['bbox'],
        'distance_map': dist
    }