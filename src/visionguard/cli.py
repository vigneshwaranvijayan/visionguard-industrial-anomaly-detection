from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from visionguard.config import load_config
from visionguard.data import list_images, load_rgb
from visionguard.evaluation import evaluate_image_folders
from visionguard.inference import InspectionService
from visionguard.models import PatchCoreDetector
from visionguard.runtime import configure_torch_runtime
from visionguard.synthetic import generate_synthetic_dataset
from visionguard.thresholding import select_cost_aware_threshold


def _train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    paths = list_images(args.normal_dir)
    if not paths:
        raise SystemExit(f"No images found in {args.normal_dir}")
    images = [load_rgb(path) for path in paths]
    detector = PatchCoreDetector(config.model, device=args.device)
    metrics = detector.fit(images)
    detector.save(args.output)
    print(json.dumps({"artifact": str(args.output), **metrics}, indent=2))


def _predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    detector = PatchCoreDetector.load(args.model, device=args.device)
    service = InspectionService(detector, config)
    image = load_rgb(args.image)
    result = service.inspect(image)
    output = result.to_dict()
    if args.overlay and result.overlay is not None:
        destination = Path(args.overlay)
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result.overlay).save(destination)
        output["overlay"] = str(destination)
    print(json.dumps(output, indent=2))


def _evaluate(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    detector = PatchCoreDetector.load(args.model, device=args.device)
    service = InspectionService(detector, config)
    metrics = evaluate_image_folders(service, args.normal_dir, args.anomaly_dir)
    print(json.dumps(metrics, indent=2))


def _calibrate(args: argparse.Namespace) -> None:
    detector = PatchCoreDetector.load(args.model, device=args.device)
    scores: list[float] = []
    labels: list[int] = []
    for label, directory in ((0, args.normal_dir), (1, args.anomaly_dir)):
        for path in list_images(directory):
            score, _ = detector.predict(load_rgb(path))
            scores.append(score)
            labels.append(label)
    selection = select_cost_aware_threshold(
        scores,
        labels,
        false_accept_cost=args.false_accept_cost,
        false_reject_cost=args.false_reject_cost,
        minimum_recall=args.minimum_recall,
    )
    detector.threshold = selection.threshold
    detector.save(args.output or args.model)
    print(json.dumps({"artifact": str(args.output or args.model), **selection.to_dict()}, indent=2))


def _generate(args: argparse.Namespace) -> None:
    counts = generate_synthetic_dataset(args.output, seed=args.seed)
    print(json.dumps({"output": str(args.output), **counts}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="visionguard")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Fit a normal-only PatchCore-style detector")
    train.add_argument("--normal-dir", required=True)
    train.add_argument("--output", default="artifacts/patchcore.pt")
    train.add_argument("--config", default="configs/mvp.yaml")
    train.add_argument("--device", default=None)
    train.set_defaults(func=_train)

    predict = subparsers.add_parser("predict", help="Inspect one image")
    predict.add_argument("--model", default="artifacts/patchcore.pt")
    predict.add_argument("--image", required=True)
    predict.add_argument("--overlay", default=None)
    predict.add_argument("--config", default="configs/mvp.yaml")
    predict.add_argument("--device", default=None)
    predict.set_defaults(func=_predict)

    evaluate = subparsers.add_parser("evaluate", help="Evaluate normal and anomalous image folders")
    evaluate.add_argument("--model", default="artifacts/patchcore.pt")
    evaluate.add_argument("--normal-dir", required=True)
    evaluate.add_argument("--anomaly-dir", required=True)
    evaluate.add_argument("--config", default="configs/mvp.yaml")
    evaluate.add_argument("--device", default=None)
    evaluate.set_defaults(func=_evaluate)

    calibrate = subparsers.add_parser("calibrate", help="Choose a cost-aware operating threshold")
    calibrate.add_argument("--model", default="artifacts/patchcore.pt")
    calibrate.add_argument("--output", default=None)
    calibrate.add_argument("--normal-dir", required=True)
    calibrate.add_argument("--anomaly-dir", required=True)
    calibrate.add_argument("--false-accept-cost", type=float, default=10.0)
    calibrate.add_argument("--false-reject-cost", type=float, default=2.0)
    calibrate.add_argument("--minimum-recall", type=float, default=0.98)
    calibrate.add_argument("--config", default="configs/mvp.yaml")
    calibrate.add_argument("--device", default=None)
    calibrate.set_defaults(func=_calibrate)

    generate = subparsers.add_parser("generate-synthetic", help="Create a small demo dataset")
    generate.add_argument("--output", default="data/synthetic")
    generate.add_argument("--seed", type=int, default=42)
    generate.set_defaults(func=_generate)

    return parser


def main() -> None:
    configure_torch_runtime()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
