"""Resume a checkpoint, optionally changing device and total epoch budget."""

import argparse

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/gpd/baseline_001/weights/last.pt")
    parser.add_argument("--device", help="For example: cpu, mps, or 0")
    parser.add_argument("--epochs", type=int, help="Total epochs including completed epochs")
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")

    class ResumeTrainer(DetectionTrainer):
        def check_resume(self, overrides):
            super().check_resume(overrides)
            # Ultralytics ignores an epochs override on ordinary resume. Set it
            # here, before the trainer builds its scheduler and optimizer.
            if self.resume and args.epochs is not None:
                self.args.epochs = args.epochs

    options = {"device": args.device} if args.device is not None else {}
    YOLO(args.checkpoint).train(resume=True, trainer=ResumeTrainer, **options)


if __name__ == "__main__":
    main()
