# Ego-Vehicle Turn Detection

A Python pipeline for detecting left and right turns in ego-vehicle videos using optical flow analysis.

## Pipeline

```
Video Input → Optical Flow Analysis → Turn Detection → Text Annotation → Annotated Output
```

## Features

- **Optical Flow Analysis**: Uses Farneback optical flow to analyze motion patterns
- **Turn Detection**: Detects left/right turns based on horizontal flow and rotational curl
- **Dataset-Specific Tuning**: Optimized thresholds for different datasets (KITTI, Panda, General)
- **Frame Sampling**: Processes optical flow every Nth frame for efficiency
- **Video Annotation**: Adds "Left Turn" or "Right Turn" text overlays on detected turns

## Requirements

- Python 3.8+
- OpenCV
- NumPy

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python run_turn_detection.py \
  --input input_video.mp4 \
  --output output_turn_detection.mp4 \
  --dataset kitti \
  --flow-interval 3
```

## Options

- `--input`: Input video file path (required)
- `--output`: Output annotated video path (required)
- `--dataset`: Dataset type for threshold tuning (default: `kitti`)
  - `kitti`: KITTI dataset thresholds
  - `panda`: Panda dataset thresholds
  - `general`: General purpose thresholds
- `--flow-interval`: Process optical flow every Nth frame (default: `3`)

## Output

### Annotated Video
- Green text overlay showing "Left Turn" or "Right Turn" when detected
- Only turn events are annotated (curves are detected but not displayed)
- Original video frames when no turn is detected

## Algorithm Details

The turn detection algorithm:

1. **Optical Flow**: Computes dense optical flow between consecutive frames
2. **Motion Analysis**:
   - Average horizontal flow direction
   - Curl (rotational component) of the flow field
3. **Thresholding**: Uses dataset-specific thresholds to distinguish:
   - Left/Right Turns vs. gentle curves
   - Based on flow magnitude and rotational strength

## Dataset Thresholds

- **KITTI**: Higher flow thresholds, moderate curl threshold
- **Panda**: Lower flow thresholds, low curl threshold
- **General**: Medium thresholds for general use

## Notes

- Optical flow computation is computationally intensive
- Frame sampling (`--flow-interval`) improves performance
- Turn detection is based on ego-motion patterns
- For best results, use videos with clear ego-vehicle motion

## Architecture

- `src/ego_turn_detection/optical_flow.py` — Optical flow computation and motion analysis
- `src/ego_turn_detection/turn_detector.py` — Turn detection logic with thresholds
- `src/ego_turn_detection/pipeline.py` — Main processing pipeline
- `run_turn_detection.py` — CLI entry point