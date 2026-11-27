import argparse
import json

from .pipeline import load_config, run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(description="Worker re-identification across absence (YOLOX-Nano + ByteTrack + face ID)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    s = run_pipeline(a.video, a.out, load_config(a.config), verbose=a.verbose)
    print(json.dumps({k: s[k] for k in ("frames", "fps_processing", "distinct_workers", "workers")}, indent=2))


if __name__ == "__main__":
    main()
