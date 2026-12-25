"""Phase 6.5 matched YOLOv8s training run on the existing focused split."""
from hashlib import sha256
from pathlib import Path

from check_sessions import check
from session_trial import WORK

RUN = WORK.parent / "phase65"
WEIGHTS = RUN / "yolov8s.pt"
SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"


def main():
    from ultralytics import YOLO
    check()
    if sha256(WEIGHTS.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected Ultralytics v8.4.0 YOLOv8s weights")
    config = WORK / "focus.yaml"
    if config.read_text().splitlines() != [
        f"path: {WORK.as_posix()}", "train: focus_train.txt", "val: images/val",
        "names: [hole, stain]",
    ]:
        raise ValueError("Unexpected focused training configuration")
    model = YOLO(str(WEIGHTS))
    model.train(data=str(config), epochs=10, imgsz=512, batch=12, device=0,
                workers=0, freeze=10, amp=True, seed=606, plots=False, verbose=False,
                project=str(RUN / "runs"), name="larger", close_mosaic=2)
    (RUN / "best.txt").write_text(str(Path(model.trainer.best).relative_to(RUN)))


if __name__ == "__main__":
    main()
