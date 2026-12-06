import numpy as np
from collections import deque



class KalmanFilter:
    def __init__(self, start_x, start_y):
        # State Vector [x, y, vx, vy]
        self.x = np.array([[start_x], [start_y], [0], [0]], dtype=float)
        dt = 1.0
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        self.P = np.eye(4) * 1000.0

        self.R = np.eye(2) * 10.0
        

        self.Q = np.eye(4) * 1.0

    def predict(self):

        self.x = np.dot(self.F, self.x)
        

        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        return self.x[0:2].flatten()

    def update(self, meas_x, meas_y):
        z = np.array([[meas_x], [meas_y]])

        y = z - np.dot(self.H, self.x)

        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R

        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        self.x = self.x + np.dot(K, y)

        I = np.eye(4)
        self.P = np.dot(I - np.dot(K, self.H), self.P)

        return self.x[0:2].flatten()