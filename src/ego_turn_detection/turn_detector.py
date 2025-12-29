"""Turn detection using optical flow analysis."""
from .optical_flow import OpticalFlowAnalyzer
import numpy as np


class TurnDetector:
    def __init__(self, dataset: str = "kitti", flow_interval: int = 3):
        self.dataset = dataset
        self.flow_interval = flow_interval  # Process every Nth frame
        self.flow_analyzer = OpticalFlowAnalyzer()
        self.frame_count = 0

    def detect_turn(self, frame: np.ndarray) -> str:
        """Detect turn direction in the current frame.

        Returns:
            Turn direction string or empty string if no turn detected
        """
        self.frame_count += 1

        # Only compute flow every Nth frame
        if self.frame_count % self.flow_interval != 0:
            return ""

        flow = self.flow_analyzer.compute_flow(frame)
        if flow is None:
            return ""

        direction, avg_flow, avg_curl = self.flow_analyzer.calc_shift_direction(flow, self.dataset)

        # Only return turn directions, not curves
        if direction in ["Left Turn", "Right Turn"]:
            print(f"Frame {self.frame_count}: Flow: {avg_flow:.2f}, Curl: {avg_curl:.2f} → {direction}")
            return direction

        return ""