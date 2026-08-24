"""
Person Detection Module using YOLOv8.

This module provides real-time person detection for crowd analysis.
It uses YOLOv8 pretrained on COCO dataset (class 0 = person).

Features:
- Multi-scale test-time augmentation (TTA) for better detection
- Image tiling for small object detection in large frames
- Non-maximum suppression (NMS) to merge overlapping detections
- Proximity-based risk detection for crowd safety

Author: Kumbh Mela Crowd Detection System
"""

import cv2  # OpenCV for image processing
import numpy as np  # Numerical computations
from pathlib import Path  # File path handling
from itertools import combinations  # Generate combinations for proximity analysis

# Import YOLOv8 from ultralytics
try:
    from ultralytics import YOLO  # YOLOv8 object detection
except ImportError:
    raise ImportError(
        "ultralytics is required. Install with: pip install ultralytics"
    )


class PersonDetector:
    """
    YOLOv8-based person detector for exact crowd counting.
    
    This class:
    - Loads YOLOv8 model (pretrained or custom trained)
    - Detects persons in frames with bounding boxes
    - Generates density heatmaps from detections
    - Analyzes proximity risk for crowd safety
    """

    def __init__(
        self,
        model_size="yolov8s",  # YOLOv8 variant (n/s/m/l/x)
        confidence=0.25,  # Minimum detection confidence
        device=None,  # Device to run on ('cpu' or 'cuda')
        proximity_threshold=80,  # Pixel distance for "close" people
        use_tta=True,  # Enable test-time augmentation
        tile_size=640,  # Tile size for large images
        tile_overlap=128,  # Overlap between tiles
        custom_model_path=None,  # Path to custom trained model
    ):
        """
        Initialize the PersonDetector.
        
        Args:
            model_size: YOLOv8 variant - larger = more accurate but slower
            confidence: Minimum confidence for detections (0-1)
            device: 'cpu', 'cuda', or None for auto-detect
            proximity_threshold: Pixel distance to consider people "close"
            use_tta: Test-time augmentation improves accuracy
            tile_size: Size of tiles for splitting large images
            tile_overlap: Overlap to avoid splitting people at edges
            custom_model_path: Path to custom .pt model file
        """
        # Store detection parameters
        self.confidence = confidence  # Confidence threshold
        self.person_class_id = 0  # COCO class 0 = person
        self.proximity_threshold = proximity_threshold  # Risk distance
        self.cluster_min_size = 4  # Min people for risk cluster (changed from 2 to 4)
        self.use_tta = use_tta  # Test-time augmentation flag
        self.tile_size = tile_size  # Tile size for large images
        self.tile_overlap = tile_overlap  # Tile overlap

        # Load model (custom or pretrained)
        self.model = None
        if custom_model_path:
            custom_path = Path(custom_model_path)
            if custom_path.exists():
                try:
                    print(f"Loading custom trained model: {custom_model_path}")
                    self.model = YOLO(str(custom_path))
                except Exception as e:
                    print(f"Failed to load custom model: {e}. Falling back to pretrained.")
                    self.model = None
            else:
                print(f"Custom model not found: {custom_model_path}. Using pretrained.")

        if self.model is None:
            model_name = f"{model_size}.pt"
            print(f"Loading pretrained model: {model_name}")
            self.model = YOLO(model_name)

        # Move model to specified device if provided
        if device:
            self.model.to(device)

    def detect_persons(self, frame):
        """
        Detect persons in a single frame with optional TTA and tiling.
        
        Args:
            frame: numpy array (H, W, 3) in BGR format (OpenCV default)
        
        Returns:
            count: Exact number of persons detected
            boxes: List of bounding boxes [x1, y1, x2, y2, confidence]
            density_map: Heatmap array (H, W) based on detection positions
            risk_info: Dictionary with proximity risk analysis
        """
        h, w = frame.shape[:2]  # Get frame dimensions

        # Choose detection strategy based on config
        if self.use_tta:
            # TTA: detect on original + flipped, merge with NMS
            boxes = self._detect_with_tta(frame)
        elif w > self.tile_size or h > self.tile_size:
            # Large frame: use tiling for better small person detection
            boxes = self._detect_with_tiling(frame)
        else:
            # Single detection pass (fast)
            boxes = self._detect_single(frame)

        count = len(boxes)  # Count detected persons
        
        # Generate density heatmap from detections
        density_map = self._generate_density_map(frame.shape[:2], boxes)
        
        # Analyze proximity risk
        risk_info = self._analyze_proximity_risk(boxes, frame.shape[:2])

        return count, boxes, density_map, risk_info

    def _detect_single(self, frame, conf=None):
        """
        Run single detection pass on a frame.
        
        Args:
            frame: Input frame (BGR)
            conf: Confidence threshold (overrides default)
        
        Returns:
            boxes: List of [x1, y1, x2, y2, confidence]
        """
        # Use provided confidence or default
        if conf is None:
            conf = self.confidence

        # Run YOLOv8 prediction
        # classes=[0] means only detect persons (COCO class 0)
        results = self.model.predict(
            frame,  # Input image
            conf=conf,  # Confidence threshold
            classes=[self.person_class_id],  # Only detect persons
            verbose=False,  # Suppress output
        )

        boxes = []  # Initialize empty box list
        
        # Process results
        if results and len(results) > 0:
            result = results[0]  # Get first result (single image)
            
            # Check if any boxes were detected
            if result.boxes is not None and len(result.boxes) > 0:
                for box in result.boxes:  # Iterate through each detection
                    # Extract bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    # Extract confidence score
                    c = float(box.conf[0])
                    # Add to list as [x1, y1, x2, y2, confidence]
                    boxes.append([float(x1), float(y1), float(x2), float(y2), c])

        return boxes  # Return detected boxes

    def _detect_with_tta(self, frame):
        """
        Test-time augmentation: run detection on original + horizontally flipped.
        
        TTA improves detection by:
        1. Running on original image
        2. Running on horizontally flipped image
        3. Merging results with NMS
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            boxes: Merged detections after NMS
        """
        all_boxes = []  # Collect all detections

        # Detection on original frame
        boxes_orig = self._detect_single(frame)
        all_boxes.extend(boxes_orig)  # Add to list

        # Detection on horizontally flipped frame
        frame_flipped = cv2.flip(frame, 1)  # Flip horizontally (code 1)
        boxes_flipped = self._detect_single(frame_flipped)
        
        # Flip box coordinates back to original frame
        w = frame.shape[1]  # Get frame width
        for box in boxes_flipped:  # Iterate through flipped detections
            x1, y1, x2, y2, conf = box  # Unpack box
            # Flip x-coordinates: new_x = width - old_x
            all_boxes.append([w - x2, y1, w - x1, y2, conf])

        # Merge overlapping detections with NMS
        return self._nms(all_boxes, iou_threshold=0.5)

    def _detect_with_tiling(self, frame):
        """
        Split large frames into overlapping tiles, detect on each, merge.
        
        This is useful for:
        - Detecting small persons in large images
        - Maintaining resolution for distant people
        
        Args:
            frame: Input frame (BGR)
        
        Returns:
            boxes: Merged detections after NMS
        """
        h, w = frame.shape[:2]  # Get frame dimensions
        all_boxes = []  # Collect all detections

        # Calculate stride (step size) = tile_size - overlap
        stride = self.tile_size - self.tile_overlap

        # Iterate through frame in tiles
        for y in range(0, h, stride):  # Vertical tiling
            for x in range(0, w, stride):  # Horizontal tiling
                # Calculate tile boundaries
                y_end = min(y + self.tile_size, h)  # Clamp to frame height
                x_end = min(x + self.tile_size, w)  # Clamp to frame width
                y_start = max(0, y_end - self.tile_size)  # Adjust start if needed
                x_start = max(0, x_end - self.tile_size)  # Adjust start if needed

                # Extract tile from frame
                tile = frame[y_start:y_end, x_start:x_end]
                
                # Run detection on tile
                tile_boxes = self._detect_single(tile)

                # Convert tile coordinates back to frame coordinates
                for box in tile_boxes:
                    x1, y1, x2, y2, conf = box
                    # Add tile offset to coordinates
                    all_boxes.append([
                        x1 + x_start, y1 + y_start,
                        x2 + x_start, y2 + y_start, conf
                    ])

        # Merge overlapping detections with NMS
        return self._nms(all_boxes, iou_threshold=0.5)

    def _nms(self, boxes, iou_threshold=0.5):
        """
        Non-maximum suppression to merge overlapping detections.
        
        NMS works by:
        1. Sorting boxes by confidence (highest first)
        2. Keeping the highest confidence box
        3. Removing boxes that overlap significantly (IoU > threshold)
        4. Repeating until no boxes remain
        
        Args:
            boxes: List of [x1, y1, x2, y2, confidence]
            IoU threshold: Maximum overlap to keep both boxes
        
        Returns:
            keep: List of boxes after NMS
        """
        if not boxes:  # If no boxes, return empty list
            return []

        # Convert to numpy array for efficient computation
        boxes_array = np.array(boxes)
        
        # Extract coordinates and scores
        x1 = boxes_array[:, 0]  # All x1 coordinates
        y1 = boxes_array[:, 1]  # All y1 coordinates
        x2 = boxes_array[:, 2]  # All x2 coordinates
        y2 = boxes_array[:, 3]  # All y2 coordinates
        scores = boxes_array[:, 4]  # All confidence scores

        # Calculate areas of all boxes
        areas = (x2 - x1) * (y2 - y1)
        
        # Sort by confidence (highest first)
        order = scores.argsort()[::-1]

        keep = []  # Indices of boxes to keep
        
        # Process boxes until none remain
        while len(order) > 0:
            i = order[0]  # Get highest confidence box
            keep.append(i)  # Keep it

            # Calculate IoU with remaining boxes
            xx1 = np.maximum(x1[i], x1[order[1:]])  # Intersection x1
            yy1 = np.maximum(y1[i], y1[order[1:]])  # Intersection y1
            xx2 = np.minimum(x2[i], x2[order[1:]])  # Intersection x2
            yy2 = np.minimum(y2[i], y2[order[1:]])  # Intersection y2

            # Calculate intersection area
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            
            # Calculate IoU (Intersection over Union)
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            # Keep boxes with IoU below threshold
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]  # Update order (skip first box)

        return [boxes[i] for i in keep]  # Return kept boxes

    def _generate_density_map(self, shape, boxes):
        """
        Generate a density heatmap from bounding box centers.
        
        Creates a Gaussian blob at each person's center location.
        The density map visualizes where people are concentrated.
        
        Args:
            shape: (height, width) of the output map
            boxes: List of [x1, y1, x2, y2, confidence]
        
        Returns:
            density_map: Numpy array (H, W) with gaussian blobs
        """
        h, w = shape  # Get output dimensions
        density_map = np.zeros((h, w), dtype=np.float32)  # Initialize empty map

        if not boxes:  # If no detections
            return density_map  # Return empty map

        # Calculate minimum sigma based on image size for visibility
        min_sigma = max(h, w) / 40  # Ensure blobs are visible even for small detections

        for box in boxes:  # Iterate through each detection
            x1, y1, x2, y2, conf = box  # Unpack box
            
            # Calculate center point
            cx = (x1 + x2) / 2  # Center x
            cy = (y1 + y2) / 2  # Center y

            # Calculate Gaussian sigma based on box size
            bw = max(x2 - x1, 1)  # Box width (min 1)
            bh = max(y2 - y1, 1)  # Box height (min 1)
            sigma = max(bw, bh) / 3  # Sigma = max dimension / 3 (larger for better coverage)
            sigma = max(sigma, min_sigma)  # Ensure minimum visibility

            # Calculate radius for Gaussian (3 sigma rule)
            radius = int(sigma * 3)
            
            # Calculate bounds for this Gaussian
            x_min = max(0, int(cx) - radius)  # Clamp to image
            x_max = min(w, int(cx) + radius + 1)  # Clamp to image
            y_min = max(0, int(cy) - radius)  # Clamp to image
            y_max = min(h, int(cy) + radius + 1)  # Clamp to image

            # Create meshgrid for Gaussian computation
            xx, yy = np.meshgrid(
                np.arange(x_min, x_max),  # X coordinates
                np.arange(y_min, y_max)   # Y coordinates
            )
            
            # Compute Gaussian function
            gaussian = np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)
            )
            
            # Add Gaussian to density map (weighted by confidence)
            density_map[y_min:y_max, x_min:x_max] += gaussian * conf

        return density_map  # Return density map

    def _analyze_proximity_risk(self, boxes, frame_shape):
        """
        Analyze proximity risk by finding clusters of people close together.
        
        Risk levels:
        - safe: Adequate spacing between people
        - low: Some pairs within threshold
        - moderate: Small clusters forming
        - high: Multiple people very close
        - critical: Large tight clusters (immediate risk)
        
        Args:
            boxes: List of [x1, y1, x2, y2, confidence]
            frame_shape: (height, width) of the frame
        
        Returns:
            risk_info: Dictionary with cluster analysis and risk level
        """
        # Handle case with less than 2 people
        if len(boxes) < 2:
            return {
                "has_risk_cluster": False,  # No risk clusters
                "risk_level": "safe",  # Default safe level
                "risk_message": "No crowd risk detected",  # Info message
                "clusters": [],  # Empty cluster list
                "total_in_clusters": 0,  # No people in clusters
                "closest_pair_distance": None,  # No pairs
                "total_close_pairs": 0,  # No close pairs
            }

        # Calculate center points for all detected people
        centers = []  # List of (x, y) centers
        for box in boxes:  # Iterate through each detection
            cx = (box[0] + box[2]) / 2  # Center x
            cy = (box[1] + box[3]) / 2  # Center y
            centers.append((cx, cy))  # Add to centers list

        # Find all pairs of people within proximity threshold
        pairs = list(combinations(range(len(centers)), 2))  # All possible pairs
        close_pairs = []  # Pairs within threshold
        
        for i, j in pairs:  # Iterate through all pairs
            # Calculate Euclidean distance
            dist = np.sqrt(
                (centers[i][0] - centers[j][0]) ** 2 +
                (centers[i][1] - centers[j][1]) ** 2
            )
            if dist < self.proximity_threshold:  # If within threshold
                close_pairs.append((i, j, dist))  # Add to close pairs

        # Build clusters using DFS (Depth-First Search)
        clusters = []  # List of clusters
        if close_pairs:  # If there are close pairs
            # Create adjacency list
            adjacency = {i: set() for i in range(len(centers))}
            for i, j, _ in close_pairs:  # Add edges
                adjacency[i].add(j)  # i is connected to j
                adjacency[j].add(i)  # j is connected to i

            # Find connected components (clusters)
            visited = set()  # Track visited nodes
            for node in range(len(centers)):  # For each person
                if node not in visited:  # If not visited
                    cluster = set()  # New cluster
                    stack = [node]  # Start DFS from this node
                    
                    # DFS to find all connected people
                    while stack:
                        current = stack.pop()  # Get next node
                        if current not in visited:
                            visited.add(current)  # Mark as visited
                            cluster.add(current)  # Add to cluster
                            # Add unvisited neighbors to stack
                            for neighbor in adjacency[current]:
                                if neighbor not in visited:
                                    stack.append(neighbor)
                    
                    # Only keep clusters with 2+ people
                    if len(cluster) >= 2:
                        # Calculate cluster center
                        cluster_centers = [centers[i] for i in cluster]
                        avg_x = np.mean([c[0] for c in cluster_centers])
                        avg_y = np.mean([c[1] for c in cluster_centers])
                        clusters.append({
                            "indices": list(cluster),  # Person indices
                            "size": len(cluster),  # Cluster size
                            "center": (float(avg_x), float(avg_y)),  # Center point
                        })

        # Filter for risky clusters (4+ people)
        risky_clusters = [
            c for c in clusters if c["size"] >= self.cluster_min_size
        ]
        total_in_clusters = sum(c["size"] for c in risky_clusters)

        # Determine risk level based on cluster sizes
        # Only flag as high risk when 4+ people are in a cluster
        if risky_clusters:  # If 4+ person cluster exists
            max_cluster_size = max(c["size"] for c in risky_clusters)
            if max_cluster_size >= 6:  # Very large cluster (6+)
                risk_level = "critical"
                risk_message = f"DANGER: {max_cluster_size} people in tight cluster!"
            else:  # Exactly 4-5 person cluster
                risk_level = "high"
                risk_message = f"WARNING: {max_cluster_size} people very close together"
        else:  # No clusters of 4+ people
            risk_level = "safe"
            risk_message = "Spacing is adequate"

        # Return complete risk analysis
        return {
            "has_risk_cluster": len(risky_clusters) > 0,  # Boolean flag
            "risk_level": risk_level,  # Risk level string
            "risk_message": risk_message,  # Human-readable message
            "clusters": risky_clusters,  # List of risky clusters
            "total_in_clusters": total_in_clusters,  # Total people in risk zones
            "closest_pair_distance": (
                float(min(pair[2] for pair in close_pairs))
                if close_pairs
                else None
            ),
            "total_close_pairs": len(close_pairs),  # Total close pairs
        }

    def draw_detections(self, frame, boxes, count, risk_info=None):
        """
        Draw bounding boxes, count, and risk info on frame.
        
        This function:
        - Draws green boxes for normal detections
        - Draws red boxes for people in risk clusters
        - Shows person count overlay
        - Displays risk warnings if clusters detected
        
        Args:
            frame: Original frame (BGR)
            boxes: List of [x1, y1, x2, y2, confidence]
            count: Person count
            risk_info: Optional risk analysis dictionary
        
        Returns:
            annotated: Frame with drawings
        """
        annotated = frame.copy()  # Create copy to draw on

        # Define colors for different risk levels
        risk_colors = {
            "safe": (0, 255, 0),        # Green
            "low": (0, 255, 255),       # Yellow
            "moderate": (0, 165, 255),  # Orange
            "high": (0, 0, 255),        # Red
            "critical": (0, 0, 200),    # Dark Red
        }

        # Get indices of people in risk clusters
        cluster_indices = set()  # Set of indices in risky clusters
        if risk_info and risk_info.get("clusters"):  # If clusters exist
            for cluster in risk_info["clusters"]:  # Iterate clusters
                if cluster["size"] >= self.cluster_min_size:
                    cluster_indices.update(cluster["indices"])  # Add indices

        # Draw each detection
        for idx, box in enumerate(boxes):  # Iterate through boxes
            x1, y1, x2, y2, conf = box  # Unpack box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # Convert to int

            # Choose color based on cluster membership
            if idx in cluster_indices:  # Person in risk cluster
                color = (0, 0, 255)  # Red for risk
                thickness = 3  # Thicker border
            else:  # Normal detection
                color = (0, 255, 0)  # Green for normal
                thickness = 2  # Normal border

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Draw confidence label
            label = f"{conf:.2f}"  # Format confidence
            (tw, th), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            # Draw label background
            cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            # Draw label text
            cv2.putText(
                annotated, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )

        # Draw person count
        risk_level = risk_info.get("risk_level", "safe") if risk_info else "safe"
        risk_color = risk_colors.get(risk_level, (0, 255, 0))

        # Draw count text (white outline + black text for visibility)
        text = f"Persons: {count}"
        cv2.putText(annotated, text, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(annotated, text, (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 1)

        # Draw risk warnings if clusters detected
        if risk_info and risk_info.get("has_risk_cluster"):
            risk_text = risk_info["risk_message"]
            # Draw risk message (white outline + colored text)
            cv2.putText(annotated, risk_text, (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3)
            cv2.putText(annotated, risk_text, (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, risk_color, 2)

            # Draw cluster statistics
            cluster_text = (
                f"Clusters: {len(risk_info['clusters'])} | "
                f"People in risk zones: {risk_info['total_in_clusters']}"
            )
            cv2.putText(annotated, cluster_text, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(annotated, cluster_text, (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, risk_color, 1)

            # Draw circles around risk clusters
            for cluster in risk_info.get("clusters", []):
                if cluster["size"] >= self.cluster_min_size:
                    cx, cy = int(cluster["center"][0]), int(cluster["center"][1])
                    radius = max(40, cluster["size"] * 15)  # Size based on cluster
                    cv2.circle(annotated, (cx, cy), radius, risk_color, 3)
                    cv2.putText(
                        annotated, f"RISK x{cluster['size']}", (cx - 30, cy - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, risk_color, 2
                    )

        return annotated  # Return annotated frame

    def generate_heatmap_overlay(self, frame, density_map, alpha=0.4):
        """
        Generate heatmap overlay on frame.
        
        Creates a color-coded heatmap showing crowd density:
        - Blue: Low density
        - Green: Medium density
        - Yellow/Red: High density
        
        Args:
            frame: Original frame (BGR)
            density_map: Density array (H, W)
            alpha: Blending factor (0-1, higher = more heatmap)
        
        Returns:
            overlay: Frame with heatmap overlay
        """
        # Normalize density map to 0-255 range
        dmin = density_map.min()  # Minimum density
        dmax = density_map.max()  # Maximum density

        if dmax > dmin:  # Avoid division by zero
            density_norm = ((density_map - dmin) / (dmax - dmin) * 255).astype(np.uint8)
        else:
            density_norm = np.zeros_like(density_map, dtype=np.uint8)

        # Apply colormap (JET: blue -> green -> yellow -> red)
        heatmap = cv2.applyColorMap(density_norm, cv2.COLORMAP_JET)

        # Resize heatmap to match frame if needed
        if heatmap.shape[:2] != frame.shape[:2]:
            heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))

        # Blend original frame with heatmap
        return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
