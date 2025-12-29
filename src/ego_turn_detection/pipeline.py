"""Main pipeline for ego-vehicle turn detection."""
import cv2
import os
from .turn_detector import TurnDetector


class EgoTurnDetectionPipeline:
    def __init__(self, dataset: str = "kitti", flow_interval: int = 3):
        self.dataset = dataset
        self.flow_interval = flow_interval

    def run(self, input_video: str, output_video: str):
        """Process video and output annotated video with turn detections."""
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video {input_video}")

        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        # Create output directory if needed
        output_dir = os.path.dirname(output_video)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (frame_width, frame_height))

        # Initialize turn detector
        turn_detector = TurnDetector(self.dataset, self.flow_interval)

        # Text overlay settings
        font = cv2.FONT_HERSHEY_COMPLEX
        font_scale = 1.5
        font_color = (0, 255, 0)  # Green
        line_type = 2

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect turn
            turn_direction = turn_detector.detect_turn(frame)

            # Annotate frame if turn detected
            annotated_frame = frame.copy()
            if turn_direction:
                cv2.putText(annotated_frame, turn_direction, (50, 90),
                           font, font_scale, font_color, line_type)

            out.write(annotated_frame)
            frame_idx += 1

            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx} frames...")

        cap.release()
        out.release()
        print(f"Completed: {output_video}")