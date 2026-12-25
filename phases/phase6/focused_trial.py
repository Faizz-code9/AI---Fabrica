"""Validation-only follow-up. Keep every target image and a fixed background sample."""
import csv
import random
from ultralytics import YOLO
from session_trial import HERE, WORK


def main():
    with (WORK/"manifest.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["split"]=="train"]
    positives=[r for r in rows if int(r["boxes"])]
    backgrounds=[r for r in rows if not int(r["boxes"])]
    assert (len(positives),len(backgrounds))==(547,1206)
    chosen=positives+random.Random(606).sample(backgrounds,200)
    train_file=WORK/"focus_train.txt"
    train_file.write_text("".join((WORK/"images/train"/r["file"]).as_posix()+"\n" for r in chosen))
    config=WORK/"focus.yaml"
    config.write_text(f"path: {WORK.as_posix()}\ntrain: focus_train.txt\nval: images/val\nnames: [hole, stain]\n")
    model=YOLO(str(HERE/"yolov8n.pt"))
    model.train(data=str(config),epochs=10,imgsz=512,batch=12,device=0,
                workers=0,freeze=10,amp=True,seed=606,plots=False,verbose=False,
                project=str(WORK/"runs"),name="focused",close_mosaic=2)
    print("Best checkpoint",model.trainer.best)
    (WORK/"focused_checkpoint.txt").write_text(str(model.trainer.best.relative_to(WORK)))


if __name__=="__main__":
    main()
