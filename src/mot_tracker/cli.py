"""Command line: track, download, detect, evaluate."""

import argparse
import json
from pathlib import Path


def _points(text):
    values = [float(v) for v in text.split(",")]
    if len(values) < 4 or len(values) % 2:
        raise argparse.ArgumentTypeError("expected x1,y1,x2,y2,...")
    return list(zip(values[::2], values[1::2], strict=True))


def _line(text):
    points = _points(text)
    if len(points) != 2:
        raise argparse.ArgumentTypeError("a line is x1,y1,x2,y2")
    return points


def cmd_track(args):
    from .analytics import LineCounter, SpeedEstimator, Zone
    from .detector import Detector
    from .video import Scene, load_calibration, run

    def scene(fps):
        speed = (
            SpeedEstimator(*load_calibration(args.calibration), fps) if args.calibration else None
        )
        return Scene([LineCounter(*p) for p in args.line], [Zone(p, fps) for p in args.zone], speed)

    detector = Detector(args.weights, args.size, args.classes, args.device)
    print(
        json.dumps(run(args.source, detector, scene, args.output, args.show, args.limit), indent=2)
    )


def cmd_download(args):
    from .download import download

    download(args.data)


def _cache(args):
    return args.data.parent / "detections" / f"{Path(args.weights).stem}-{args.size}"


def cmd_detect(args):
    from .detector import Detector
    from .evaluate import cache_detections

    detector = Detector(args.weights, args.size, "person", args.device)
    for info in sorted(args.data.glob("*/seqinfo.ini")):
        cache_detections(info.parent, _cache(args) / f"{info.parent.name}.npy", detector)
        print(f"detected: {info.parent.name}", flush=True)


def cmd_evaluate(args):
    from .evaluate import evaluate

    table, frames = evaluate(args.data, _cache(args), args.half)
    for name, r in table.items():
        print(
            f"{name:<24} HOTA {r['HOTA']:.2f}  AssA {r['AssA']:.2f}  MOTA {r['MOTA']:.2f}  "
            f"IDF1 {r['IDF1']:.2f}  IDSW {r['IDSW']:>4}  {r['ms_per_frame']:.1f} ms"
        )
    report = dict(
        weights=args.weights, size=args.size, half=args.half, frames=frames, trackers=table
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(prog="mot-tracker", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def add(name, function, detector=True):
        sub = commands.add_parser(name)
        sub.set_defaults(function=function)
        if detector:
            sub.add_argument("--weights", default="yolo11n.pt")
            sub.add_argument("--size", type=int, default=640, help="network input size")
            sub.add_argument("--device", help="cpu, mps or cuda:0; default: best available")
        if name != "track":
            sub.add_argument("--data", type=Path, default=Path("data/MOT17"))
        return sub

    track = add("track", cmd_track)
    track.add_argument("source", help="video file, camera number (0) or image folder")
    track.add_argument("--classes", choices=("person", "vehicle", "all"), default="all")
    track.add_argument("--line", type=_line, action="append", default=[], metavar="X1,Y1,X2,Y2")
    track.add_argument("--zone", type=_points, action="append", default=[], metavar="X1,Y1,...")
    track.add_argument("--calibration", type=Path, help="JSON with four known ground points")
    track.add_argument("--output", type=Path, help="write an annotated .mp4")
    track.add_argument("--show", action="store_true", help="open a live window")
    track.add_argument("--limit", type=int, help="stop after this many frames")
    add("download", cmd_download, detector=False)
    add("detect", cmd_detect)
    score = add("evaluate", cmd_evaluate)
    score.add_argument("--half", choices=("first", "second", "full"), default="second")
    score.add_argument("--output", type=Path, default=Path("results/evaluation.json"))
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.function(args)
