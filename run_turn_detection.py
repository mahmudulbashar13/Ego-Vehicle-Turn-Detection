#!/usr/bin/env python3
"""CLI runner for ego-vehicle turn detection."""
import argparse
from src.ego_turn_detection.pipeline import EgoTurnDetectionPipeline


def main():
    p = argparse.ArgumentParser(description="Detect ego-vehicle turns in videos")
    p.add_argument("--input", required=True, help="Input video path")
    p.add_argument("--output", required=True, help="Output video path")
    p.add_argument("--dataset", default="kitti", choices=["general", "kitti", "panda"],
                   help="Dataset type for threshold tuning")
    p.add_argument("--flow-interval", type=int, default=3,
                   help="Process optical flow every Nth frame")
    args = p.parse_args()

    pipeline = EgoTurnDetectionPipeline(
        dataset=args.dataset,
        flow_interval=args.flow_interval
    )
    pipeline.run(args.input, args.output)


if __name__ == "__main__":
    main()