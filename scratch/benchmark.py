import cv2
import numpy as np
import time

def benchmark():
    # Simulate a typical ROI frame size (e.g., 1000x1000 pixels)
    img = np.random.randint(0, 256, (1000, 1000, 3), dtype=np.uint8)
    
    # Warm up
    for _ in range(10):
        cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        
    n_runs = 1000
    
    # BGR to HSV
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_time = (time.perf_counter() - start) / n_runs * 1000
    
    # BGR to LAB
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab_time = (time.perf_counter() - start) / n_runs * 1000
    
    # BGR to YCrCb
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb_time = (time.perf_counter() - start) / n_runs * 1000
    
    print(f"BGR to HSV: {hsv_time:.4f} ms")
    print(f"BGR to LAB: {lab_time:.4f} ms")
    print(f"BGR to YCrCb: {ycrcb_time:.4f} ms")

if __name__ == "__main__":
    benchmark()
