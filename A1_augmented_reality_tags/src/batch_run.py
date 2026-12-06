import os
import subprocess

# Paths
VIDEO_DIR = "assets/videos_and_intrinsics"
OUTPUT_DIR = "output"
INTRINSICS = "assets/videos_and_intrinsics/camera_intrinsics/K.npy"
MODEL = "assets/model2.obj"
TEMPLATE = "assets/iitd_logo_template.jpg"

VIDEOS = [f"webcam{i}.mp4" for i in range(1, 7)]

PYTHON = "python"
MAIN = "src/main.py"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def run_command(cmd):
    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)

for video in VIDEOS:

    video_path = f"{VIDEO_DIR}/{video}"

    # Task 1
    out1 = f"{OUTPUT_DIR}/{video.replace('.mp4','')}_task1.mp4"
    run_command([
        PYTHON, MAIN,
        "--video", video_path,
        "--intrinsics", INTRINSICS,
        "--output", out1
    ])

    # Task 2
    out2 = f"{OUTPUT_DIR}/{video.replace('.mp4','')}_task2.mp4"
    run_command([
        PYTHON, MAIN,
        "--video", video_path,
        "--template", TEMPLATE,
        "--intrinsics", INTRINSICS,
        "--output", out2
    ])

    # Task 3
    out3 = f"{OUTPUT_DIR}/{video.replace('.mp4','')}_task3.mp4"
    run_command([
        PYTHON, MAIN,
        "--video", video_path,
        "--model", MODEL,
        "--intrinsics", INTRINSICS,
        "--output", out3
    ])

print("\nALL PROCESSING COMPLETE")

subprocess.run([
    "rclone",
    "copy",
    OUTPUT_DIR,
    "gdrive:",
    "--drive-root-folder-id",
    "1fKApKnWH4TEb4HllKN6z1Gaht1eeGIQc",
    "-P"
])
