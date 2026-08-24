"""
Risk Analysis Module for Crowd Detection.

Calculates crowd status and risk levels based on density estimates.
Uses configurable thresholds from config.yaml.

IMPORTANT: Risk scores are PROTOTYPE/MODEL-DERIVED indicators,
NOT official safety assessments.
"""

import numpy as np
import yaml
from pathlib import Path
import json


class CrowdRiskAnalyzer:
    """Analyze crowd density and calculate risk levels."""

    def __init__(self, config):
        """
        Args:
            config: configuration dictionary with risk thresholds
        """
        self.risk_config = config["risk"]
        self.density_thresholds = self.risk_config["density_thresholds"]
        self.status_labels = self.risk_config["status_labels"]
        self.risk_scores = self.risk_config["risk_scores"]
        self.risk_levels = self.risk_config["risk_levels"]

    def get_crowd_status(self, avg_density):
        """
        Determine crowd status based on average density.

        Args:
            avg_density: average density value

        Returns:
            status: crowd status label
        """
        if avg_density <= self.density_thresholds["low"]:
            return self.status_labels["low"]
        elif avg_density <= self.density_thresholds["moderate"]:
            return self.status_labels["moderate"]
        elif avg_density <= self.density_thresholds["high"]:
            return self.status_labels["high"]
        else:
            return self.status_labels["very_high"]

    def get_risk_score(self, avg_density):
        """
        Calculate risk score (0-100) based on average density.

        Uses linear interpolation within each risk band.

        Args:
            avg_density: average density value

        Returns:
            risk_score: float between 0 and 100
        """
        thresholds = [
            self.density_thresholds["low"],
            self.density_thresholds["moderate"],
            self.density_thresholds["high"],
            self.density_thresholds["very_high"],
        ]
        score_bands = [
            self.risk_scores["low"],
            self.risk_scores["moderate"],
            self.risk_scores["high"],
            self.risk_scores["very_high"],
        ]

        if avg_density <= thresholds[0]:
            # Linear scale from 0 to low threshold
            if thresholds[0] > 0:
                score = (avg_density / thresholds[0]) * score_bands[0][1]
            else:
                score = 0
        elif avg_density <= thresholds[1]:
            t = (avg_density - thresholds[0]) / (thresholds[1] - thresholds[0])
            score = score_bands[0][1] + t * (score_bands[1][1] - score_bands[0][1])
        elif avg_density <= thresholds[2]:
            t = (avg_density - thresholds[1]) / (thresholds[2] - thresholds[1])
            score = score_bands[1][1] + t * (score_bands[2][1] - score_bands[1][1])
        elif avg_density <= thresholds[3]:
            t = (avg_density - thresholds[2]) / (thresholds[3] - thresholds[2])
            score = score_bands[2][1] + t * (score_bands[3][1] - score_bands[2][1])
        else:
            score = 100

        return min(max(score, 0), 100)

    def get_risk_level(self, risk_score):
        """
        Determine risk level from score.

        Args:
            risk_score: risk score (0-100)

        Returns:
            risk_level: risk level label
        """
        if risk_score <= self.risk_scores["low"][1]:
            return self.risk_levels["low"]
        elif risk_score <= self.risk_scores["moderate"][1]:
            return self.risk_levels["moderate"]
        elif risk_score <= self.risk_scores["high"][1]:
            return self.risk_levels["high"]
        else:
            return self.risk_levels["very_high"]

    def analyze_video_results(self, video_results):
        """
        Analyze video processing results and compute risk metrics.

        Args:
            video_results: dict from VideoProcessor.process_video()

        Returns:
            analysis: dict with complete analysis results
        """
        frame_data = video_results.get("frame_data", [])
        stats = video_results.get("statistics", {})

        if not frame_data:
            return {"error": "No frame data available"}

        # Compute density-based metrics
        counts = [d["estimated_count"] for d in frame_data]
        densities = [d["mean_density"] for d in frame_data]

        avg_count = np.mean(counts)
        peak_count = np.max(counts)
        avg_density = np.mean(densities)
        peak_density = np.max(densities)

        # Risk assessment
        crowd_status = self.get_crowd_status(avg_density)
        risk_score = self.get_risk_score(avg_density)
        risk_level = self.get_risk_level(risk_score)

        # Status counts
        status_counts = {label: 0 for label in self.status_labels.values()}
        for d in densities:
            status = self.get_crowd_status(d)
            status_counts[status] += 1

        # Risk counts
        risk_counts = {label: 0 for label in self.risk_levels.values()}
        for d in densities:
            score = self.get_risk_score(d)
            level = self.get_risk_level(score)
            risk_counts[level] += 1

        analysis = {
            "disclaimer": (
                "PROTOTYPE/MODEL-DERIVED INDICATOR ONLY. "
                "Not an official safety assessment."
            ),
            "crowd_metrics": {
                "avg_estimated_count": round(avg_count, 1),
                "peak_estimated_count": round(peak_count, 1),
                "min_estimated_count": round(np.min(counts), 1),
                "avg_density": round(avg_density, 6),
                "peak_density": round(peak_density, 6),
                "std_density": round(float(np.std(densities)), 6),
            },
            "risk_assessment": {
                "crowd_status": crowd_status,
                "risk_score": round(risk_score, 1),
                "risk_level": risk_level,
                "thresholds_used": self.density_thresholds,
            },
            "status_distribution": status_counts,
            "risk_distribution": risk_counts,
            "frame_count": len(frame_data),
            "duration_seconds": frame_data[-1]["timestamp"] if frame_data else 0,
            "time_series": [
                {
                    "timestamp": d["timestamp"],
                    "count": d["estimated_count"],
                    "density": d["mean_density"],
                    "status": self.get_crowd_status(d["mean_density"]),
                    "risk_level": self.get_risk_level(self.get_risk_score(d["mean_density"])),
                }
                for d in frame_data
            ],
        }

        return analysis

    def save_analysis(self, analysis, output_path):
        """Save analysis results to JSON file."""
        with open(output_path, "w") as f:
            json.dump(analysis, f, indent=2)
        print(f"Analysis saved to {output_path}")
