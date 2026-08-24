"""
Video Processing Pipeline - ACCURATE DETECTION + HEATMAP.
"""

import cv2
import numpy as np
import json
import imageio
from pathlib import Path
from src.detection.person_detector import PersonDetector


class VideoProcessor:
    """Video processor with accurate detection and heatmap."""

    def __init__(self, config):
        """Initialize with accuracy settings."""
        self.config = config
        self.output_fps = config["video"]["output_fps"]
        self.heatmap_alpha = config["video"].get("heatmap_alpha", 0.5)
        self.frame_skip = config["video"].get("frame_skip", 2)
        self.max_frame_size = config["video"].get("max_frame_size", 960)
        self.max_frames = config["video"].get("max_frames", 150)

        # Resolve custom model path relative to project root
        custom_model = config["video"].get("custom_model_path", None)
        if custom_model and not Path(custom_model).is_absolute():
            project_root = Path(__file__).parent.parent
            custom_model = str(project_root / custom_model)

        # Accurate detector
        self.detector = PersonDetector(
            model_size=config["video"].get("yolo_model", "yolov8n"),
            confidence=config["video"].get("confidence", 0.10),
            use_tta=config["video"].get("use_tta", False),
            tile_size=config["video"].get("tile_size", 640),
            tile_overlap=config["video"].get("tile_overlap", 128),
            custom_model_path=custom_model,
        )

    def _resize_frame(self, frame, max_size):
        """Resize frame for detection."""
        h, w = frame.shape[:2]
        if max(h, w) <= max_size:
            return frame, 1.0
        scale = max_size / max(h, w)
        return cv2.resize(frame, (int(w * scale), int(h * scale))), scale

    def process_video(self, video_path, output_dir=None, progress_callback=None):
        """Process video with accurate detection and heatmap."""
        video_path = Path(video_path)
        
        if output_dir is None:
            output_dir = Path("outputs")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        def report(pct, msg):
            if progress_callback:
                progress_callback(pct, msg)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_duration = total_frames / original_fps if original_fps > 0 else 0

        # Limit frames to max_frames if set
        effective_total = min(total_frames, self.max_frames) if self.max_frames else total_frames
        frames_to_process = effective_total // self.frame_skip
        output_video_path = output_dir / f"{video_path.stem}_crowd_analysis.mp4"

        frame_data = []
        overlay_frames = []
        processed_count = 0
        frame_idx = 0
        last_boxes = []
        last_count = 0
        last_risk_info = {"has_risk_cluster": False, "risk_level": "safe",
                          "risk_message": "No data", "total_in_clusters": 0,
                          "total_close_pairs": 0, "clusters": []}
        last_density = np.zeros((height, width), dtype=np.float32)

        report(0.05, "Loading model...")
        report(0.1, f"Processing {frames_to_process} frames...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Stop after max_frames
            if self.max_frames and frame_idx >= self.max_frames:
                break

            # Skip frames for speed
            if frame_idx % self.frame_skip != 0:
                timestamp = frame_idx / original_fps if original_fps > 0 else 0
                frame_data.append({
                    "frame_idx": frame_idx,
                    "timestamp": round(timestamp, 2),
                    "exact_count": last_count,
                    "boxes": [],
                    "mean_density": 0,
                    "max_density": 0,
                    "risk_info": last_risk_info,
                })
                
                # Draw on skipped frame
                display_frame = frame.copy()
                if last_density.max() > 0:
                    display_frame = self.detector.generate_heatmap_overlay(
                        display_frame, last_density, alpha=self.heatmap_alpha
                    )
                if last_boxes:
                    display_frame = self.detector.draw_detections(
                        display_frame, last_boxes, last_count, last_risk_info
                    )
                
                # Add person count text - large and visible
                count_text = f"Persons: {last_count}"
                frame_text = f"Frame: {frame_idx}/{effective_total}"
                # White outline for visibility
                cv2.putText(display_frame, count_text, (10, 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 5)
                cv2.putText(display_frame, count_text, (10, 45),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 3)
                # Frame counter
                cv2.putText(display_frame, frame_text, (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
                cv2.putText(display_frame, frame_text, (10, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
                
                overlay_frames.append(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
                frame_idx += 1
                continue

            # Resize for detection
            resized_frame, scale = self._resize_frame(frame, self.max_frame_size)

            # Detect persons
            count, boxes, density_map, risk_info = self.detector.detect_persons(resized_frame)

            # Scale boxes back to original size
            if scale != 1.0:
                boxes = [
                    [int(b[0]/scale), int(b[1]/scale), int(b[2]/scale), int(b[3]/scale), b[4]]
                    for b in boxes
                ]

            # Store for skipped frames
            last_boxes = boxes
            last_count = count
            last_risk_info = risk_info
            last_density = density_map

            # Generate display frame with heatmap
            display_frame = frame.copy()
            
            # Add heatmap overlay
            if density_map.max() > 0:
                display_frame = self.detector.generate_heatmap_overlay(
                    display_frame, density_map, alpha=self.heatmap_alpha
                )
            
            # Draw bounding boxes
            display_frame = self.detector.draw_detections(
                display_frame, boxes, count, risk_info
            )
            
            # Add person count text (large, visible)
            count_text = f"Persons: {count}"
            frame_text = f"Frame: {frame_idx}/{effective_total}"
            # White outline for visibility
            cv2.putText(display_frame, count_text, (10, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 5)
            cv2.putText(display_frame, count_text, (10, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 3)
            # Frame counter
            cv2.putText(display_frame, frame_text, (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
            cv2.putText(display_frame, frame_text, (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

            timestamp = frame_idx / original_fps if original_fps > 0 else 0

            frame_data.append({
                "frame_idx": frame_idx,
                "timestamp": round(timestamp, 2),
                "exact_count": count,
                "boxes": [[int(b[0]), int(b[1]), int(b[2]), int(b[3]), round(b[4], 3)] for b in boxes],
                "mean_density": float(density_map.mean()),
                "max_density": float(density_map.max()),
                "risk_info": {
                    "has_risk_cluster": risk_info.get("has_risk_cluster", False),
                    "risk_level": risk_info.get("risk_level", "safe"),
                    "risk_message": risk_info.get("risk_message", "No data"),
                    "total_in_clusters": risk_info.get("total_in_clusters", 0),
                    "total_close_pairs": risk_info.get("total_close_pairs", 0),
                    "clusters": risk_info.get("clusters", []),
                },
            })

            overlay_frames.append(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB))
            
            processed_count += 1
            frame_idx += 1

            pct = 0.1 + 0.85 * (processed_count / frames_to_process) if frames_to_process > 0 else 0.5
            report(pct, f"Processed {processed_count}/{frames_to_process} ({count} persons)")

        cap.release()

        # Write output video
        if overlay_frames:
            writer = imageio.get_writer(
                str(output_video_path),
                fps=self.output_fps,
                codec="libx264",
                quality=8,
                pixelformat="yuv420p",
                macro_block_size=2,
            )
            for frame in overlay_frames:
                writer.append_data(frame)
            writer.close()

        report(1.0, "Done!")

        # Calculate statistics
        counts = [d["exact_count"] for d in frame_data]
        densities = [d["mean_density"] for d in frame_data]
        risk_frames = sum(1 for d in frame_data if d["risk_info"]["has_risk_cluster"])
        risk_level_counts = {}
        for d in frame_data:
            level = d["risk_info"]["risk_level"]
            risk_level_counts[level] = risk_level_counts.get(level, 0) + 1

        results = {
            "video_path": str(video_path),
            "output_video": str(output_video_path),
            "total_frames": total_frames,
            "max_frames": self.max_frames,
            "processed_frames": processed_count,
            "original_fps": original_fps,
            "output_fps": self.output_fps,
            "video_duration_seconds": round(video_duration, 2),
            "resolution": [width, height],
            "frame_data": frame_data,
            "statistics": {
                "avg_count": float(np.mean(counts)) if counts else 0,
                "peak_count": int(np.max(counts)) if counts else 0,
                "min_count": int(np.min(counts)) if counts else 0,
                "total_unique_detections": sum(counts),
                "avg_density": float(np.mean(densities)) if densities else 0,
                "peak_density": float(np.max(densities)) if densities else 0,
                "std_density": float(np.std(densities)) if densities else 0,
                "risk_frames": risk_frames,
                "risk_frame_pct": round(risk_frames / len(frame_data) * 100, 1) if frame_data else 0,
                "risk_level_distribution": risk_level_counts,
            },
        }

        results_path = output_dir / f"{video_path.stem}_analysis.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

        return results
