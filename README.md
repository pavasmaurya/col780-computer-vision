# COL780 Computer Vision (IIT Delhi, 2026)

| # | Assignment | Highlights |
|---|---|---|
| A1 | [Augmented reality with custom fiducial markers](A1_augmented_reality_tags) | Detects and decodes 8×8 AR tags **without OpenCV homography/warp functions**: Sobel edges → PCA line fitting → quadrilaterals → SVD homography → ID decoding; 2D/3D augmentation with pose from homography; Kalman stabilisation. |
| A2 | [Structure-from-Motion: mapping & localisation](A2_structure_from_motion) | Incremental SfM: F/E-matrix estimation, pose recovery, triangulation, PnP registration, bundle adjustment, localisation of unseen frames; compared with COLMAP. |
| A3 | [Land-use classification: CNNs vs ViTs](A3_eurosat_cnn_vs_vit) | EuroSAT; ResNet-18 (CE / focal), ResNet-18 + SE, DeiT-3 and DyT variants; best **98.93%** test accuracy; Grad-CAM and attention maps. |
| A4 | [Detectors on thermal-IR aerial data](A4_thermal_aerial_detection) | BIRDSAI: YOLOv8 vs Faster R-CNN + FPN (CE vs focal) vs Deformable DETR fine-tuning regimes; sim-to-real with domain randomisation (**+71% relative mAP**). `dev_version/` holds the development code. |

Datasets and trained weights are not included; see each folder's README / requirements.
