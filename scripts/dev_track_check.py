import sys, time, cv2, numpy as np
sys.path.insert(0, "src")
from wreid.detector import YoloxNanoDetector, DetectorConfig
from wreid.tracker import ByteTracker, TrackerConfig
det = YoloxNanoDetector(DetectorConfig(model_path="models/yolox_nano.onnx"))
tr = ByteTracker(TrackerConfig())
cap = cv2.VideoCapture(sys.argv[1]); n=0; per={}
vw=None
while True:
    ok, f = cap.read()
    if not ok: break
    n+=1
    out = tr.update(det.detect(f))
    for tid,b,s in out:
        per.setdefault(tid,[]).append(n)
        cv2.rectangle(f,(int(b[0]),int(b[1])),(int(b[2]),int(b[3])),(0,255,0),2)
        cv2.putText(f,f"T{tid} {s:.2f}",(int(b[0]),int(b[1])-6),0,0.8,(0,255,0),2)
    if vw is None:
        vw=cv2.VideoWriter("/home/claude/w/track_out.mp4",cv2.VideoWriter_fourcc(*"mp4v"),24,(f.shape[1],f.shape[0]))
    vw.write(f)
vw.release()
print("frames",n)
for tid,fr in per.items():
    print(f"T{tid}: {len(fr)} frames, first={fr[0]} last={fr[-1]}, gaps={[ (a,b) for a,b in zip(fr,fr[1:]) if b-a>1]}")
