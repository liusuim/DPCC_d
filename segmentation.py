# -*- coding: utf-8 -*-
"""
Semantic segmentation pipeline for tunnel images:
- Illumination correction
- Reflection removal
- Color-based segmentation
- Refinement via morphology
"""

import cv2
import numpy as np
from sklearn.cluster import KMeans
from typing import Dict, Tuple, Optional, List
from .utils import to_python_types

class TunnelImageSegmenter:


    def __init__(self):
        self.color_map = {
            'wall': [139, 69, 19],       # brown
            'alert': [0, 0, 255],       # red
            'light': [0, 255, 255],     # yellow
            'arch': [100, 100, 100],    # gray
            'shadow': [50, 50, 50],     # dark gray
            'floor': [0, 255, 0],       # green (ground)
            'car': [255, 255, 255]      # white (track markings)
        }

    def correct_illumination(self, image: np.ndarray) -> np.ndarray:

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        corrected_gray = clahe.apply(gray)
        return cv2.cvtColor(corrected_gray, cv2.COLOR_GRAY2BGR)

    def remove_reflections(self, image: np.ndarray) -> np.ndarray:

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 0, 220]), np.array([180, 30, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        if not np.any(mask):
            return image.copy()
        non_reflect_mask = cv2.bitwise_not(mask)
        if np.sum(non_reflect_mask) == 0:
            return image.copy()
        mean_bgr = np.mean(image[non_reflect_mask > 0], axis=0).astype(np.uint8)
        result = image.copy()
        result[mask > 0] = mean_bgr
        return result

    def segment_by_color(self, image: np.ndarray) -> np.ndarray:

        height, width = image.shape[:2]
        segmentation = np.zeros((height, width, 3), dtype=np.uint8)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        y_coords = np.arange(height).reshape(-1, 1)
        y_center = height * 0.5
        y_weight = 1.0 - np.abs(y_coords - y_center) / (height * 0.6)
        y_weight = np.clip(y_weight, 0.0, 1.0)

        # Shadow: low intensity
        shadow_mask = (gray < 40) | (hsv[:, :, 2] < 50)
        segmentation[shadow_mask] = self.color_map['shadow']

        # Road/floor: mid-gray, lower half
        road_gray_mask = (gray >= 80) & (gray <= 160)
        road_vertical_mask = y_coords > height * 0.25
        road_mask = road_gray_mask & road_vertical_mask & (y_weight > 0.3)
        segmentation[road_mask] = self.color_map['floor']

        # Wall: side regions, mid-gray, not shadow/road
        wall_gray_mask = (gray >= 60) & (gray <= 120)
        x_coords = np.arange(width).reshape(1, -1)
        left_edge = x_coords < width * 0.2
        right_edge = x_coords > width * 0.8
        wall_side_mask = left_edge | right_edge
        wall_mask = wall_gray_mask & wall_side_mask & (~shadow_mask) & (~road_mask)
        segmentation[wall_mask] = self.color_map['wall']

        # White track markings (small elongated)
        white_mask_raw = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 30, 255]))
        track_region = np.zeros_like(white_mask_raw)
        track_region[int(height * 0.3):int(height * 0.9), int(width * 0.25):int(width * 0.75)] = 255
        white_mask_raw = cv2.bitwise_and(white_mask_raw, track_region)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        white_mask_clean = cv2.morphologyEx(white_mask_raw, cv2.MORPH_OPEN, kernel, iterations=1)
        white_mask_clean = cv2.morphologyEx(white_mask_clean, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(white_mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_white_mask = np.zeros_like(white_mask_clean)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 30 or area > width * height * 0.005:
                continue
            rect = cv2.minAreaRect(cnt)
            w, h = rect[1]
            if w == 0 or h == 0:
                continue
            aspect = max(w, h) / min(w, h)
            length = max(w, h)
            if length < width * 0.25 and aspect > 4:
                cv2.drawContours(valid_white_mask, [cnt], -1, 255, -1)
        segmentation[valid_white_mask] = self.color_map['car']

        # Yellow lights (top region)
        yellow_mask_raw = cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255]))
        top_region = np.zeros_like(yellow_mask_raw)
        top_region[:int(height * 0.25), :] = 255
        yellow_mask_raw = cv2.bitwise_and(yellow_mask_raw, top_region)

        contours_y, _ = cv2.findContours(yellow_mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_yellow_mask = np.zeros_like(yellow_mask_raw)
        for cnt in contours_y:
            area = cv2.contourArea(cnt)
            if 50 < area < 800:
                rect = cv2.minAreaRect(cnt)
                w, h = rect[1]
                aspect = max(w, h) / min(w, h)
                if aspect < 5:
                    cv2.drawContours(valid_yellow_mask, [cnt], -1, 255, -1)
        segmentation[valid_yellow_mask] = self.color_map['light']

        # Red alerts (small blobs)
        red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        contours_r, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        small_red_mask = np.zeros_like(red_mask)
        for cnt in contours_r:
            if cv2.contourArea(cnt) < 500:
                cv2.drawContours(small_red_mask, [cnt], -1, 255, -1)
        segmentation[small_red_mask] = self.color_map['alert']

        # Remaining pixels: cluster by LAB brightness
        remaining_mask = np.all(segmentation == [0, 0, 0], axis=2)
        if np.any(remaining_mask):
            remaining_lab = lab[remaining_mask]
            if len(remaining_lab) > 100:
                kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
                labels = kmeans.fit_predict(remaining_lab)
                centers = kmeans.cluster_centers_
                brightness = centers[:, 0]  # L channel
                sorted_idx = np.argsort(brightness)[::-1]
                cluster_colors = [
                    self.color_map['arch'],
                    self.color_map['wall']
                ]
                seg_coords = np.where(remaining_mask)
                for i, color in enumerate(cluster_colors):
                    if i < len(sorted_idx):
                        cluster_id = sorted_idx[i]
                        mask_i = (labels == cluster_id)
                        idx = np.arange(len(seg_coords[0]))[mask_i]
                        segmentation[seg_coords[0][idx], seg_coords[1][idx]] = color

        return segmentation

    def refine_segmentation(self, segmentation: np.ndarray) -> np.ndarray:

        refined = np.zeros_like(segmentation)
        for label, color in self.color_map.items():
            color_arr = np.array(color)
            mask = np.all(segmentation == color_arr, axis=2).astype(np.uint8) * 255
            if np.sum(mask) == 0:
                continue
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            refined[mask > 0] = color
        return refined

    def segment_roi(self, roi_bgr: np.ndarray) -> Dict[str, np.ndarray]:

        if roi_bgr.size == 0 or roi_bgr.shape[0] < 10 or roi_bgr.shape[1] < 10:
            return {'refined': np.zeros_like(roi_bgr)}

        no_ref = self.remove_reflections(roi_bgr)
        corrected = self.correct_illumination(no_ref)
        seg = self.segment_by_color(corrected)
        refined = self.refine_segmentation(seg)

        return {
            'original_roi': roi_bgr,
            'no_reflections': no_ref,
            'corrected': corrected,
            'segmentation': seg,
            'refined': refined
        }