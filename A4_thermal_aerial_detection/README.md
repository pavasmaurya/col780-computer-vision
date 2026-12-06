# Assignment 4 - Comparative Analysis of Object Detection Frameworks

**Course:** COL7680/JRL7680/COL780 (Spring 2026), Introduction to Computer Vision
**Roll No.:** 2023EE10973
**Dataset:** BIRDSAI (long-wave thermal IR aerial nighttime imagery; classes = Animals, Humans)

This repository contains the code, training/evaluation scripts, and report for
the four assignment tasks:

| Task | Detector | Setting | Marks |
| ---- | -------- | ------- | ----- |
| 1 | YOLOv8 (single-stage) | Real -> Real | 15 |
| 2 | Faster R-CNN + FPN, CE vs Focal | Real -> Real | 25 |
| 3 | Deformable DETR (Pretrained + 3 fine-tuning regimes) | Real -> Real | 40 |
| 4 | Domain Adaptation (heavy-augmentation YOLO) | Synthetic -> Real | +10 bonus |

---

## Environment

Python 3.9+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

The Faster R-CNN, DETR, and YOLO checkpoints together require approximately
8 GB of disk space; trained model files are NOT stored in this repository.
A Google Drive link with all checkpoints is provided in the report.

## Repository layout

```
2023EE10973_HW4/
    common/                  shared utilities (BIRDSAI loader, mAP evaluator,
                             YOLO converter, visualization, plotting)
    task1/                   YOLO single-stage detector (Task 1)
    task2/                   Faster R-CNN + FPN, from scratch (Task 2)
    task3/                   Deformable DETR fine-tuning (Task 3)
    task4/                   Domain-adaptation drivers + DA-FRCNN / DA-DETR (Task 4)
    report/report.tex        LaTeX source of the assignment report
    report/report.pdf        compiled assignment report
    assets/                  loss-vs-epoch curves, qualitative figures, IITD logo
    requirements.txt
    run_all.sh               end-to-end reproduction script
```

## Reproduction

The dataset is expected to live at a path that contains both `TrainReal`,
`TestReal`, `TrainSimulation`, and (optionally) `TestSimulation`
sub-directories, each with the BIRDSAI MOT layout
(`images/<seq>/...` and `annotations/[tracking/]<seq>.csv`).

```bash
./run_all.sh /path/to/BIRDSAI
```

Or run any individual task:

```bash
bash task1/task1.sh  train     /path/to/BIRDSAI
bash task1/task1.sh  evaluate  /path/to/BIRDSAI
bash task1/task1.sh  visualize /path/to/BIRDSAI

bash task2/task2.sh  ce        train     /path/to/BIRDSAI
bash task2/task2.sh  focal     train     /path/to/BIRDSAI
bash task2/task2.sh  both      evaluate  /path/to/BIRDSAI

bash task3/task3.sh  exp1      train     /path/to/BIRDSAI
bash task3/task3.sh  exp2      train     /path/to/BIRDSAI
bash task3/task3.sh  exp3      train     /path/to/BIRDSAI
bash task3/task3.sh  all       evaluate  /path/to/BIRDSAI

bash task4/task4.sh  yolo  none train    /path/to/BIRDSAI
bash task4/task4.sh  yolo  da   train    /path/to/BIRDSAI
bash task4/task4.sh  yolo  da   evaluate /path/to/BIRDSAI
```

## Evaluation protocol

mAP@IoU 0.5 on `TestReal` (16 videos / 15 494 frames). Each frame is treated
as an independent image. Scale buckets are assigned per-VIDEO based on the
mean GT bounding-box area: small (`< 200 px^2`), medium (`200..2000 px^2`),
large (`> 2000 px^2`). All implementation details and assumptions live in
`report/report.pdf`.
