import sys, time, cv2, numpy as np
sys.path.insert(0, "src")
from wreid.detector import YoloxNanoDetector, DetectorConfig
det = YoloxNanoDetector(DetectorConfig(model_path="models/yolox_nano.onnx"))
cap = cv2.VideoCapture(sys.argv[1]); n=0; rows=[]; t0=time.time()
while True:
    ok, f = cap.read()
    if not ok: break
    d = det.detect(f); rows.append(d); n+=1
dt=time.time()-t0
print(f"frames={n} fps={n/dt:.1f}")
for i in range(0,n,10):
    d=rows[i]; print(i, [(int(b[0]),int(b[1]),int(b[2]),int(b[3]),round(float(b[4]),2)) for b in d][:3])
