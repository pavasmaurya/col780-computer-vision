import os
import cv2
import numpy as np

OUTPUT_DIR = "../output"
# 1. Updated filename per your request
CALIB_FILE = os.path.join(OUTPUT_DIR, "camera_intrinsics_low.npz")

CHECKERBOARD = (9, 6)   # internal corners
SQUARE_SIZE = 0.025 

def save_intrinsics(K, dist):
    np.savez(CALIB_FILE, K=K, dist=dist)
    print("Saved calibration to:", CALIB_FILE)

def load_intrinsics():
    if not os.path.exists(CALIB_FILE):
        return None, None
    data = np.load(CALIB_FILE)
    print("Loaded saved calibration.")
    return data["K"], data["dist"]

def calibrate_camera():
    print("\n=== AUTO CAMERA CALIBRATION (640x480) ===")
    print("Move checkerboard slowly in different positions.")
    print("Capturing automatically...\n")

    cap = cv2.VideoCapture(0)
    
    # 2. Force webcam to low latency resolution BEFORE capturing
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0],
                           0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints = []
    imgpoints = []

    capture_count = 0
    last_capture_time = 0
    required_captures = 30

    while capture_count < required_captures:

        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        ret_cb, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        display = frame.copy()

        if ret_cb:
            cv2.drawChessboardCorners(display, CHECKERBOARD, corners, ret_cb)

            current_time = cv2.getTickCount() / cv2.getTickFrequency()

            # capture every 1.5 seconds
            if current_time - last_capture_time > 1.5:
                objpoints.append(objp)
                imgpoints.append(corners)
                capture_count += 1
                last_capture_time = current_time
                print(f"Captured frame {capture_count}/{required_captures}")

        cv2.putText(display,
                    f"Captured: {capture_count}/{required_captures}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        cv2.imshow("Calibration", display)

        # Press ESC to quit early
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    if capture_count < 8:
        print("Not enough captures.")
        return None, None

    # Calibrate the camera
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, gray.shape[::-1], None, None
    )

    print("\nCalibration Done.")
    print("Intrinsic Matrix K:\n", K)

    save_intrinsics(K, dist)

    return K, dist

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    K, dist = load_intrinsics()

    if K is None:
        K, dist = calibrate_camera()
        if K is None:
            print("Calibration failed.")
            return

if __name__ == "__main__":
    main()