"""Command-line entry point."""
from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="crowd-risk")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the virtual-alley feature pipeline")
    demo.add_argument("--site", default="configs/virtual_alley.json")
    demo.add_argument("--out", default="outputs/demo")
    mall = commands.add_parser("mall-demo", help="Process ordered Mall frame annotations as a sequence")
    mall.add_argument("--data", default="../원본데이터/Mall_Dataset/mall_dataset")
    mall.add_argument("--site", default="configs/mall_virtual_alley.json")
    mall.add_argument("--out", default="outputs/mall_demo")
    mall.add_argument("--frame-interval-s", type=float, default=1.0)
    mall.add_argument("--max-frame-shift-px", type=float, default=60.0)
    mall.add_argument("--rho-high", type=float, default=3.0)
    mall.add_argument("--limit-frames", type=int)
    mall_count = commands.add_parser("mall-count-baseline", help="Train total-count baseline on Mall's precomputed features")
    mall_count.add_argument("--data", default="../원본데이터/Mall_Dataset/mall_dataset")
    mall_count.add_argument("--out", default="outputs/mall_count")
    track = commands.add_parser("features", help="Extract 9 features from track CSV")
    track.add_argument("--tracks", required=True)
    track.add_argument("--site", required=True)
    track.add_argument("--out", required=True)
    track.add_argument("--rho-high", type=float)
    track.add_argument("--min-confidence", type=float, default=0.25)
    track.add_argument("--session-id", required=True)
    track.add_argument("--date", required=True)
    video = commands.add_parser("video-tracks", help="Detector/Tracker on video")
    video.add_argument("--video", required=True)
    video.add_argument("--site", required=True)
    video.add_argument("--weights", required=True)
    video.add_argument("--out", required=True)
    video.add_argument("--every-s", type=float, default=0.5)
    video.add_argument("--person-class-id", type=int, default=0)
    csrnet = commands.add_parser("csrnet-compare", help="CSRNet count/density comparison")
    csrnet.add_argument("--video", required=True)
    csrnet.add_argument("--site", required=True)
    csrnet.add_argument("--weights", required=True)
    csrnet.add_argument("--out", required=True)
    ev = commands.add_parser("evaluate-step1", help="Compare counts to manual truth")
    ev.add_argument("--features", required=True)
    ev.add_argument("--truth", required=True)
    ev.add_argument("--out", required=True)
    ev_tracks = commands.add_parser("evaluate-tracks", help="Compare trajectories to manually annotated tracks")
    ev_tracks.add_argument("--predicted", required=True)
    ev_tracks.add_argument("--truth", required=True)
    ev_tracks.add_argument("--site", required=True)
    ev_tracks.add_argument("--out", required=True)
    ev_tracks.add_argument("--rho-high", type=float)
    train = commands.add_parser("train", help="Train calibrated ordinal XGBoost")
    train.add_argument("--features", nargs="+", required=True)
    train.add_argument("--labels", required=True)
    train.add_argument("--model-dir", required=True)
    predict = commands.add_parser("predict", help="Predict grades, abstaining when invalid")
    predict.add_argument("--features", nargs="+", required=True)
    predict.add_argument("--model-dir", required=True)
    predict.add_argument("--out", required=True)
    proxy_fit = commands.add_parser("proxy-fit", help="Fit unlabelled reference quantiles")
    proxy_fit.add_argument("--features", nargs="+", required=True)
    proxy_fit.add_argument("--out", required=True)
    proxy_fit.add_argument("--reference-end-s", type=float)
    proxy_score = commands.add_parser("proxy-score", help="Apply research interaction rules")
    proxy_score.add_argument("--features", nargs="+", required=True)
    proxy_score.add_argument("--reference", required=True)
    proxy_score.add_argument("--out", required=True)
    proxy_score.add_argument("--rules", choices=("v2", "v3"), default="v3")
    proxy_score.add_argument("--policy", help="Grade policy JSON (default: configs/grade_policy.json)")
    pixel_train = commands.add_parser("pixel-train", help="Train raw-pixel Mall head/count baseline")
    pixel_train.add_argument("--data", default="../원본데이터/Mall_Dataset/mall_dataset")
    pixel_train.add_argument("--gray", default="outputs/mall_gray")
    pixel_train.add_argument("--out", default="models/mall_pixel_baseline.npz")
    pixel_run = commands.add_parser("pixel-run", help="Infer head positions from grayscale frames")
    pixel_run.add_argument("--gray", default="outputs/mall_gray")
    pixel_run.add_argument("--model", default="models/mall_pixel_baseline.npz")
    pixel_run.add_argument("--site", default="configs/mall_virtual_alley.json")
    pixel_run.add_argument("--out", default="outputs/mall_pixel_demo")
    pixel_run.add_argument("--start", type=int, default=801)
    pixel_run.add_argument("--end", type=int, default=900)
    pixel_run.add_argument("--frame-interval-s", type=float, default=1.0)
    pixel_eval = commands.add_parser("pixel-evaluate", help="Compare inferred heads with Mall labels")
    pixel_eval.add_argument("--tracks", default="outputs/mall_pixel_demo/pixel_predicted_tracks.csv")
    pixel_eval.add_argument("--data", default="../원본데이터/Mall_Dataset/mall_dataset")
    pixel_eval.add_argument("--start", type=int, default=801)
    pixel_eval.add_argument("--end", type=int, default=900)
    pixel_eval.add_argument("--frame-interval-s", type=float, default=1.0)
    pixel_eval.add_argument("--out", default="outputs/mall_pixel_demo/pixel_evaluation.json")
    rtmdet = commands.add_parser("rtmdet-run", help="Pretrained RTMDet person detection on ordered JPEGs")
    rtmdet.add_argument("--frames", default="../원본데이터/Mall_Dataset/mall_dataset/frames")
    rtmdet.add_argument("--config", required=True)
    rtmdet.add_argument("--checkpoint", required=True)
    rtmdet.add_argument("--site", default="configs/mall_virtual_alley.json")
    rtmdet.add_argument("--out", default="outputs/mall_rtmdet")
    rtmdet.add_argument("--start", type=int, default=801)
    rtmdet.add_argument("--end", type=int, default=900)
    rtmdet.add_argument("--frame-interval-s", type=float, default=1.0)
    rtmdet.add_argument("--confidence", type=float, default=0.3)
    rtmdet.add_argument("--device", default="cpu")
    rtmdet.add_argument("--rho-high", type=float, default=3.0)
    tv = commands.add_parser("torchvision-run", help="Pretrained TorchVision person detection on ordered JPEGs")
    tv.add_argument("--frames", default="../원본데이터/Mall_Dataset/mall_dataset/frames")
    tv.add_argument("--checkpoint", default="models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth")
    tv.add_argument("--site", default="configs/mall_virtual_alley.json")
    tv.add_argument("--out", default="outputs/mall_torchvision")
    tv.add_argument("--start", type=int, default=801)
    tv.add_argument("--end", type=int, default=900)
    tv.add_argument("--frame-interval-s", type=float, default=1.0)
    tv.add_argument("--confidence", type=float, default=0.3)
    tv.add_argument("--device", default="cpu")
    tv.add_argument("--rho-high", type=float, default=3.0)
    dashboard = commands.add_parser("dashboard", help="Open the read-only Mall result dashboard")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard_export = commands.add_parser("dashboard-export", help="Generate offline replay HTML and copy Mall frames")
    dashboard_export.add_argument("--out", default="dashboard/mall_replay.html")
    args = parser.parse_args()
    if args.command == "demo":
        from .demo import make_demo
        result = make_demo(args.site, args.out)
    elif args.command == "mall-demo":
        from .mall import prepare_mall
        result = prepare_mall(args.data, args.site, args.out, args.frame_interval_s,
                              args.max_frame_shift_px, args.rho_high, args.limit_frames)
    elif args.command == "mall-count-baseline":
        from .mall_count import train_mall_count
        result = train_mall_count(args.data, args.out)
    elif args.command == "features":
        from .features import run_tracks
        rows = run_tracks(args.tracks, args.site, args.out, args.rho_high,
                          args.session_id, args.date, args.min_confidence)
        result = {"windows": len(rows), "out": args.out,
                  "quality_ok": sum(r["feature_quality"] == "ok" for r in rows)}
    elif args.command == "video-tracks":
        from .video import video_to_tracks
        result = video_to_tracks(args.video, args.site, args.weights, args.out,
                                 args.every_s, person_class_id=args.person_class_id)
    elif args.command == "csrnet-compare":
        from .csrnet import compare_video
        result = compare_video(args.video, args.site, args.weights, args.out)
    elif args.command == "evaluate-step1":
        from .evaluation import evaluate_counts
        result = evaluate_counts(args.features, args.truth, args.out)
    elif args.command == "evaluate-tracks":
        from .evaluation import evaluate_tracks
        result = evaluate_tracks(args.predicted, args.truth, args.site, args.out, args.rho_high)
    elif args.command == "train":
        from .stage2 import train as train_model
        result = train_model(args.features, args.labels, args.model_dir)
    elif args.command == "proxy-fit":
        from .risk_proxy import fit_reference
        result = fit_reference(args.features, args.out, args.reference_end_s)
    elif args.command == "proxy-score":
        from .risk_proxy import score
        result = score(args.features, args.reference, args.out, args.rules, args.policy)
    elif args.command == "pixel-train":
        from .pixel_baseline import train_pixel
        result = train_pixel(args.data, args.gray, args.out)
    elif args.command == "pixel-run":
        from .pixel_baseline import run_pixel
        result = run_pixel(args.gray, args.model, args.site, args.out,
                           args.start, args.end, args.frame_interval_s)
    elif args.command == "pixel-evaluate":
        from .pixel_baseline import evaluate_pixel
        result = evaluate_pixel(args.tracks, args.data, args.start, args.end,
                                args.out, args.frame_interval_s)
    elif args.command == "rtmdet-run":
        from .rtmdet_adapter import infer_sequence
        result = infer_sequence(args.frames, args.config, args.checkpoint, args.site,
                                args.out, args.start, args.end, args.frame_interval_s,
                                args.confidence, args.device, args.rho_high)
    elif args.command == "torchvision-run":
        from .torchvision_adapter import infer_sequence
        result = infer_sequence(args.frames, args.checkpoint, args.site,
                                args.out, args.start, args.end, args.frame_interval_s,
                                args.confidence, args.device, args.rho_high)
    elif args.command == "dashboard":
        from .dashboard_server import serve
        serve(port=args.port)
        return
    elif args.command == "dashboard-export":
        from .dashboard_server import export_offline
        result = export_offline(args.out)
    else:
        from .stage2 import predict as predict_model
        rows = predict_model(args.features, args.model_dir, args.out)
        result = {"predictions": len(rows), "out": args.out}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
