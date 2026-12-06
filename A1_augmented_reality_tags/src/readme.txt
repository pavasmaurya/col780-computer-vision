AR Tag Detection and Augmented Reality Pipeline
===============================================

Author: Pavas Maurya
Entry No: 2023EE10973
Course: COL7680 / JRL7680 / COL780 – Introduction to Computer Vision
Institution: Indian Institute of Technology Delhi


------------------------------------------------------------
OVERVIEW
------------------------------------------------------------

This project implements a complete Augmented Reality (AR) pipeline capable of detecting custom AR tags and performing both 2D and 3D augmentation in real time.

The system is built entirely using custom geometric and numerical methods without relying on specialized OpenCV functions such as cv2.findHomography or cv2.warpPerspective, as required by the assignment.

The pipeline supports:

• Robust AR tag detection using gradient-based quad detection  
• Tag ID decoding and orientation estimation  
• Perspective-correct 2D image overlay  
• Physically accurate 3D object projection  
• Kalman filter-based temporal stabilization for smooth rendering  

The system works on both prerecorded videos and live webcam streams.


------------------------------------------------------------
PROJECT STRUCTURE
------------------------------------------------------------

main.py  
    Main entry point. Handles video input, detection, tracking, and rendering.

quad_detection.py  
    Multi-scale quad detection pipeline using gradient analysis, PCA line fitting, clustering, and geometric filtering.

detection_helper.py  
    Low-level geometric utilities including convolution, Sobel gradients, connected components, line fitting, clustering, and quad validation.

task1.py  
    Homography estimation, tag warping, grid extraction, orientation detection, and tag ID decoding.

task2.py  
    2D augmented reality overlay using inverse homography and bilinear interpolation.

task3.py  
    3D augmentation pipeline including projection matrix recovery, OBJ model transformation, and manual rasterization.

tracker.py  
    Multi-object tracking system using Kalman filtering to stabilize tag corner positions.

kalman.py  
    Kalman filter implementation using constant velocity motion model.

assets/
    Contains input videos, templates, camera intrinsics, and 3D models.

output/
    Contains generated output videos.


------------------------------------------------------------
SYSTEM REQUIREMENTS
------------------------------------------------------------

Python Version:
    Python 3.8 or higher

Required Libraries:
    numpy
    opencv-python
    matplotlib

Install dependencies using:

    pip install numpy opencv-python matplotlib


------------------------------------------------------------
HOW TO RUN
------------------------------------------------------------

All tasks are executed using main.py.

General syntax:

    python3 main.py [OPTIONS]


------------------------------------------------------------
TASK 1: AR TAG DETECTION AND TRACKING
------------------------------------------------------------

Detection and ID decoding without augmentation:

    python3 main.py \
        --video "../assets/videos_and_intrinsics/multipleTags.mp4" \
        --intrinsics "../assets/videos_and_intrinsics/intrinsics.txt" \
        --output "../output/task1_output.mp4"


------------------------------------------------------------
TASK 2: 2D AUGMENTED REALITY OVERLAY
------------------------------------------------------------

Overlay template image onto detected AR tags:

    python3 main.py \
        --video "../assets/videos_and_intrinsics/multipleTags.mp4" \
        --intrinsics "../assets/videos_and_intrinsics/intrinsics.txt" \
        --template "../assets/template.png" \
        --output "../output/task2_output.mp4"


------------------------------------------------------------
TASK 3: 3D AUGMENTED REALITY PROJECTION
------------------------------------------------------------

Project 3D object onto detected AR tags:

Example 1:

    python3 main.py \
        --video "../assets/videos_and_intrinsics/camera_intrinsics/2026-02-15-004714.mp4" \
        --intrinsics "../assets/videos_and_intrinsics/camera_intrinsics/K.npy" \
        --model "../assets/model2.obj" \
        --output "../output/task3_webcam_kalman.mp4"


Example 2 (Multiple tags):

    python3 main.py \
        --video "../assets/videos_and_intrinsics/multipleTags.mp4" \
        --intrinsics "../assets/videos_and_intrinsics/intrinsics.txt" \
        --model "../assets/model2.obj" \
        --output "../output/task3_multiple_tags_1.mp4"


------------------------------------------------------------
WEBCAM INPUT
------------------------------------------------------------

To use webcam instead of video file:

    python3 main.py \
        --intrinsics "../assets/videos_and_intrinsics/intrinsics.txt" \
        --model "../assets/model2.obj"


------------------------------------------------------------
PIPELINE SUMMARY
------------------------------------------------------------

The system operates in the following stages:

1. Quad Detection
   • Sobel gradient computation
   • Edge support extraction
   • PCA-based line fitting
   • Adaptive clustering
   • Multi-scale quad detection

2. Tag Decoding
   • Homography estimation using SVD
   • Perspective warping using inverse mapping
   • Grid extraction and binary decoding
   • Orientation estimation

3. Augmentation
   • 2D overlay using inverse homography and bilinear interpolation
   • 3D projection using camera pose recovery

4. Tracking and Stabilization
   • Kalman filter tracking of tag corners
   • Smooth and stable augmentation


------------------------------------------------------------
KEY FEATURES
------------------------------------------------------------

• Fully custom homography estimation  
• Custom inverse perspective warping  
• Custom polygon rasterization  
• Custom 3D projection pipeline  
• Multi-scale detection  
• Robust under illumination and perspective variation  
• Smooth rendering using Kalman filtering  


------------------------------------------------------------
OUTPUT
------------------------------------------------------------

The program generates output videos showing:

• Detected AR tags with ID and orientation  
• 2D augmented template overlay  
• 3D object projection  
• Stabilized rendering using Kalman filtering  


------------------------------------------------------------
NOTES
------------------------------------------------------------

• No specialized OpenCV functions were used for homography, warping, or projection.
• All geometric transformations were implemented manually using linear algebra.
• The system is optimized for robustness and real-time performance.


------------------------------------------------------------
END OF FILE
------------------------------------------------------------

