"""Optical flow computation and motion analysis."""
import cv2
import numpy as np


class OpticalFlowAnalyzer:
    def __init__(self):
        self.prev_gray = None

    def compute_flow(self, frame: np.ndarray) -> np.ndarray:
        """Compute optical flow between current and previous frame."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )

        self.prev_gray = gray.copy()
        return flow

    @staticmethod
    def compute_curl(flow: np.ndarray) -> float:
        """Compute the curl (rotation) of the optical flow field."""
        du_dy, du_dx = np.gradient(flow[..., 0])
        dv_dy, dv_dx = np.gradient(flow[..., 1])
        curl = dv_dx - du_dy
        return np.mean(np.abs(curl))

    @staticmethod
    def calc_shift_direction(flow: np.ndarray, dataset: str, step: int = 8) -> str:
        """Calculate the shift direction based on optical flow."""
        h, w = flow.shape[:2]
        y, x = np.mgrid[step/2:h:step, step/2:w:step].reshape(2, -1).astype(int)
        fx, fy = flow[y, x].T

        avg_horizontal_flow = np.mean(fx)
        avg_curl = OpticalFlowAnalyzer.compute_curl(flow)

        # Dataset-specific thresholds
        if dataset == "general":
            flow_thresh_curve = 2.0
            flow_thresh_turn = 5.0
            curl_thresh_turn = 0.4
        elif dataset == "kitti":
            flow_thresh_curve = 2.0
            left_flow_thresh_turn = 10.0
            right_flow_thresh_turn = 10.0
            curl_thresh_turn = 0.35
        elif dataset == "panda":
            flow_thresh_curve = 2.0
            left_flow_thresh_turn = 3.0
            right_flow_thresh_turn = 3.0
            curl_thresh_turn = 0.15
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        direction = "Neutral"

        if avg_horizontal_flow > flow_thresh_curve:
            if avg_horizontal_flow > left_flow_thresh_turn and avg_curl > curl_thresh_turn:
                direction = "Left Turn"
            else:
                direction = "Left Curve"
        elif avg_horizontal_flow < -flow_thresh_curve:
            if abs(avg_horizontal_flow) > right_flow_thresh_turn and avg_curl > curl_thresh_turn:
                direction = "Right Turn"
            else:
                direction = "Right Curve"

        return direction, avg_horizontal_flow, avg_curl