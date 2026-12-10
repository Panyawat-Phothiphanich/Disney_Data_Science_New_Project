"""Command line interfaces. Errors return a nonzero exit status."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from .config import file_hash, load_config
from .pipeline import begin_run, execute_stage, open_run, publish_release, run_all
from .query import connect_release


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root for existing runs")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ["inventory", "quality", "infer", "features", "validate", "publish", "run", "pilot"]:
        cmd = subs.add_parser(name)
        cmd.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
        cmd.add_argument("--run-id")
        cmd.add_argument("--resume", nargs="?", const=True)
    pin = subs.add_parser("pin-model")
    pin.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    review = subs.add_parser("review")
    review.add_argument("--run-id", required=True)
    review.add_argument("--per-camera", type=int, default=12)
    review.add_argument("--cameras", nargs="*")
    labels = subs.add_parser("label-queue")
    labels.add_argument("--run-id", required=True)
    labels.add_argument("--per-camera", type=int, default=40)
    labels.add_argument("--cameras", nargs="*")
    previews = subs.add_parser("previews")
    previews.add_argument("--run-id", required=True)
    previews.add_argument("--per-camera", type=int, default=6)
    query = subs.add_parser("query")
    query.add_argument("--release", type=Path, default=Path("data/current_release.json"))
    query.add_argument("--sql", default="SELECT * FROM v_hourly_traffic LIMIT 20")
    query.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "pin-model":
            config = load_config(args.config)
            sha = file_hash(config.path(config.detector.weights))
            raw = yaml.safe_load(args.config.read_text())
            raw.setdefault("detector", {})["weights_sha256"] = sha
            if config.detector.backend == "dfine":
                raw["detector"]["auxiliary_sha256"] = {
                    name: file_hash(config.path(config.detector.weights).parent / name)
                    for name in ["config.json", "preprocessor_config.json"]
                }
            args.config.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True))
            print(f"Pinned model SHA-256: {sha}")
            return 0
        if args.command == "query":
            con = connect_release(args.release)
            try:
                result = con.execute(args.sql).fetchdf()
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    result.to_csv(args.output, index=False)
                else:
                    print(result.to_string(index=False))
            finally:
                con.close()
            return 0
        if args.command == "review":
            from .review import build_review

            config, work, run_id = open_run(args.root, args.run_id)
            print(build_review(config, work, args.per_camera, args.cameras))
            return 0
        if args.command == "label-queue":
            from .sampling import prepare_label_queue

            config, work, run_id = open_run(args.root, args.run_id)
            print(prepare_label_queue(config, work, args.per_camera, args.cameras))
            return 0
        if args.command == "previews":
            from .preview import export_previews

            config, work, run_id = open_run(args.root, args.run_id)
            print(export_previews(config, work, args.per_camera))
            return 0
        if args.command in {"run", "pilot"}:
            resume = args.run_id or (args.resume if isinstance(args.resume, str) else None)
            if args.resume is True and not args.run_id:
                raise ValueError("--resume requires a run ID")
            print(run_all(args.config, args.root, resume))
            return 0
        config, work, run_id = open_run(args.root, args.run_id) if args.run_id else begin_run(args.config)
        print(f"Run: {run_id}", flush=True)
        if args.command == "publish":
            print(publish_release(config, work, run_id))
        else:
            execute_stage(args.command, config, work, run_id)
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
