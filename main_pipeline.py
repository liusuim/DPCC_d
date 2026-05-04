# -*- coding: utf-8 -*-
"""
Main execution pipeline: CLI interface, batch processing, output generation.
"""

import os
import argparse
import json
from datetime import datetime
from typing import List, Tuple, Optional
from .utils import setup_chinese_font, imread_safe, imwrite_safe, to_python_types
from .geometry import extract_roi_from_image_and_seg
from .segmentation import TunnelImageSegmenter
from .standing_detection import detect_standing_region_from_bgr
from .utils import COLOR_TO_LABEL, GROUND_LABEL

def generate_largest_standing_visualization(
    roi_bgr: np.ndarray,
    standing_mask: np.ndarray,
    output_dir: str,
    base_name: str
) -> None:
    """
    Save visualization and metrics for the largest standing region.
    """
    h, w = roi_bgr.shape[:2]
    vis = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).copy()
    vis[standing_mask > 0] = [0, 255, 0]  # green
    imwrite_safe(os.path.join(output_dir, f'largest_standing_roi_{base_name}.png'), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    imwrite_safe(os.path.join(output_dir, f'largest_standing_mask_{base_name}.png'), standing_mask)

    info = {
        "standing_area_px": int(np.sum(standing_mask > 0)),
        "standing_ratio": float(np.sum(standing_mask > 0)) / (h * w),
        "total_roi_area_px": int(h * w),
        "valid": bool(np.sum(standing_mask) > 0)
    }
    with open(os.path.join(output_dir, f'largest_standing_info_{base_name}.json'), 'w') as f:
        json.dump(to_python_types(info), f, indent=2)


def generate_largest_class_visualization(
    refined_bgr: np.ndarray,
    output_dir: str,
    base_name: str
) -> dict:
    """
    Identify and visualize largest connected component in refined segmentation.
    """
    h, w = refined_bgr.shape[:2]
    label_map = np.zeros((h, w), dtype=np.uint8)
    for (r, g, b), lbl in COLOR_TO_LABEL.items():
        mask = (refined_bgr[:, :, 0] == b) & (refined_bgr[:, :, 1] == g) & (refined_bgr[:, :, 2] == r)
        label_map[mask] = lbl

    num_labels, labels = cv2.connectedComponents(label_map, connectivity=8)
    areas = np.bincount(labels.ravel()) if num_labels > 0 else [0]

    largest_label = 0
    largest_area = 0
    largest_mask = np.zeros((h, w), dtype=np.uint8)
    largest_class_id = 0

    if num_labels > 1:
        valid_areas = [(i, areas[i]) for i in range(1, num_labels) if areas[i] > 0]
        if valid_areas:
            largest_label, largest_area = max(valid_areas, key=lambda x: x[1])
            largest_mask = (labels == largest_label).astype(np.uint8) * 255
            if np.any(labels == largest_label):
                largest_class_id = int(label_map[labels == largest_label][0])
            else:
                largest_class_id = 0

    roi_color = cv2.cvtColor(refined_bgr, cv2.COLOR_BGR2RGB).copy()
    roi_color[largest_mask > 0] = [0, 255, 0]
    imwrite_safe(os.path.join(output_dir, f'largest_class_roi_{base_name}.png'), cv2.cvtColor(roi_color, cv2.COLOR_RGB2BGR))
    imwrite_safe(os.path.join(output_dir, f'largest_class_mask_{base_name}.png'), largest_mask)

    info = {
        "largest_connected_component_label": int(largest_label),
        "largest_connected_component_area_px": int(largest_area),
        "semantic_class_id": int(largest_class_id),
        "largest_class_ratio": float(largest_area) / (h * w) if h * w > 0 else 0.0,
        "total_roi_area_px": int(h * w),
        "is_ground": (largest_class_id == GROUND_LABEL)
    }
    with open(os.path.join(output_dir, f'largest_class_info_{base_name}.json'), 'w') as f:
        json.dump(to_python_types(info), f, indent=2)

    return info


def main():
    parser = argparse.ArgumentParser(description='Tunnel ROI Segmentation and Standing Region Detection')
    parser.add_argument('--input', type=str, required=True, help='Input image directory or file')
    parser.add_argument('--seg-input', type=str, default=None, help='Optional segmentation directory/file')
    parser.add_argument('--output', type=str, default='roi_segmentation_results', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Resolve input paths
    if os.path.isfile(args.input):
        image_paths = [args.input]
        seg_paths = [args.seg_input] if args.seg_input else [None]
    else:
        exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = sorted(set(sum([glob(os.path.join(args.input, e)) for e in exts], [])))
        seg_paths = []
        if args.seg_input:
            if os.path.isdir(args.seg_input):
                for p in image_paths:
                    base = os.path.splitext(os.path.basename(p))[0]
                    cand = glob(os.path.join(args.seg_input, f'{base}.*'))
                    seg_paths.append(cand[0] if cand else None)
            else:
                seg_paths = [args.seg_input] * len(image_paths)
        else:
            seg_paths = [None] * len(image_paths)

    if not image_paths:
        print("❌ No images found.")
        return

    print(f"✅ Found {len(image_paths)} image(s).")
    segmenter = TunnelImageSegmenter()
    setup_chinese_font()

    for i, img_path in enumerate(image_paths, 1):
        print(f"\n{'='*60}")
        print(f"[{i}/{len(image_paths)}] Processing: {os.path.basename(img_path)}")
        try:
            img = imread_safe(img_path)
            seg_img = imread_safe(seg_paths[i-1]) if seg_paths[i-1] else None

            roi, roi_info = extract_roi_from_image_and_seg(img, seg_img)
            if not roi_info['valid']:
                print("  ⚠️ ROI extraction skipped (invalid bounds).")
                continue

            seg_result = segmenter.segment_roi(roi)
            if 'refined' not in seg_result or seg_result['refined'].size == 0:
                print("  ⚠️ Segmentation failed.")
                continue

            base_name = os.path.splitext(os.path.basename(img_path))[0]
            roi_dir = os.path.join(args.output, f"roi_{base_name}")
            os.makedirs(roi_dir, exist_ok=True)

            # Save intermediate images
            cv2.imwrite(os.path.join(roi_dir, '0_roi_original.jpg'), roi)
            cv2.imwrite(os.path.join(roi_dir, '1_no_reflections.jpg'), seg_result['no_reflections'])
            cv2.imwrite(os.path.join(roi_dir, '2_corrected.jpg'), seg_result['corrected'])
            cv2.imwrite(os.path.join(roi_dir, '3_segmentation.jpg'), seg_result['segmentation'])
            cv2.imwrite(os.path.join(roi_dir, '4_refined_segmentation.jpg'), seg_result['refined'])

            # Save original image copy
            original_img_path = os.path.join(roi_dir, os.path.basename(img_path))
            imwrite_safe(original_img_path, img)
            print(f"  ✅ Original saved: {original_img_path}")

            # Save ROI metadata
            roi_bbox_global = {
                "x_min": int(roi_info['x_min']),
                "y_min": int(roi_info['y_min']),
                "x_max": int(roi_info['x_max']),
                "y_max": int(roi_info['y_max']),
                "width": int(roi_info['x_max'] - roi_info['x_min']),
                "height": int(roi_info['y_max'] - roi_info['y_min']),
                "valid": roi_info['valid'],
                "original_image": os.path.basename(img_path),
                "timestamp": datetime.now().isoformat()
            }
            with open(os.path.join(roi_dir, f'roi_info_{base_name}.json'), 'w') as f:
                json.dump(to_python_types(roi_bbox_global), f, indent=2)
            print(f"  📐 ROI bounds saved: roi_info_{base_name}.json")

            # Standing region detection
            if seg_img is not None:
                standing_res = _detect_from_grayscale(roi, roi_info['geo'])
            else:
                standing_res = _detect_from_bgr(roi, roi_info['geo'])

            seg_result.update({
                'safest_point_roi': standing_res['center'],
                'safest_dist_px': float(standing_res['distance_map'].max()) if standing_res['distance_map'] is not None else 0.0,
                'safest_bbox': standing_res['bbox'],
                'safest_area': standing_res['area'],
                'safest_mask': standing_res['mask']
            })

            if standing_res['mask'] is not None and np.sum(standing_res['mask']) > 0:
                generate_largest_standing_visualization(roi, standing_res['mask'], roi_dir, base_name)
                area_px = int(np.sum(standing_res['mask'] > 0))
                ratio = area_px / (roi.shape[0] * roi.shape[1])
                print(f"  ✅ Standing region: {area_px} px² ({ratio:.1%})")
            else:
                print("  ⚠️ No standing region detected.")

            # Largest class visualization
            try:
                largest_info = generate_largest_class_visualization(seg_result['refined'], roi_dir, base_name)
                print(f"  🏆 Largest class ID={largest_info['semantic_class_id']} ({largest_info['largest_class_ratio']:.1%})")
            except Exception as e:
                print(f"  ⚠️ Largest class visualization failed: {e}")

            # Safest point annotation
            safest = seg_result.get('safest_point_roi')
            if safest is not None:
                x_roi, y_roi = safest
                x_global = roi_info['x_min'] + x_roi
                y_global = roi_info['y_min'] + y_roi
                dist_px = seg_result['safest_dist_px']
                area = seg_result['safest_area']
                bbox = seg_result['safest_bbox']

                vis_safe = cv2.cvtColor(seg_result['refined'], cv2.COLOR_BGR2RGB).copy()
                cv2.circle(vis_safe, (x_roi, y_roi), 8, (255, 0, 0), 3)
                if bbox:
                    cv2.rectangle(vis_safe, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 255), 2)
                vis_path = os.path.join(roi_dir, '5_safest_point_in_roi.png')
                vis_safe = cv2.cvtColor(vis_safe, cv2.COLOR_RGB2BGR)
                imwrite_safe(vis_path, vis_safe)

                data = {
                    "roi_point": [x_roi, y_roi],
                    "global_point": [x_global, y_global],
                    "distance_px": dist_px,
                    "area_px": area,
                    "bbox": bbox
                }
                with open(os.path.join(roi_dir, 'safest_point.json'), 'w') as f:
                    json.dump(to_python_types(data), f, indent=2)
                print(f"  ✅ Safest point saved: safest_point.json")
            else:
                print("  ⚠️ Safest point not found.")

        except Exception as e:
            print(f"  ❌ Error processing {img_path}: {e}")

if __name__ == "__main__":
    main()