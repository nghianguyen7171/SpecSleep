#!/usr/bin/env python3
"""Run checkpoint inference and compute all evaluation tables for the SpecSleep paper.

Usage examples:
    # Evaluate Protocol 2 models (SpecSleep, SpecSleep-lr-high, CNN-BiGRU+EDR)
    python scripts/03_evaluate.py --data-dir data --checkpoint-dir checkpoints --output-dir outputs

    # Include Table II Protocol 1 comparators and Table IV ablation OOF evaluation
    python scripts/03_evaluate.py --include-comparators --ablation-oof-dir checkpoints/ablation_oof
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.eval.evaluate import (  # noqa: E402
    evaluate_ablations,
    evaluate_comparators,
    evaluate_protocol2,
)
from specsleep.eval.inference import (  # noqa: E402
    COMPARATOR_MODELS,
    PROTOCOL2_MODELS,
    SEEDS,
    run_comparator_inference,
    run_protocol2_inference,
)
from specsleep.train.trainer import resolve_device  # noqa: E402
from specsleep.utils.paths import resolve_data_paths  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate SpecSleep checkpoints across five cohorts.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-inference", action="store_true", help="Reuse saved predictions under output-dir.")
    parser.add_argument("--include-comparators", action="store_true", help="Evaluate Table II Protocol 1 comparators.")
    parser.add_argument(
        "--comparator-models",
        nargs="+",
        default=list(COMPARATOR_MODELS),
        choices=list(COMPARATOR_MODELS),
        help="Subset of Protocol 1 comparators to evaluate.",
    )
    parser.add_argument("--ecgcpc-repo-dir", type=Path, default=None, help="Path to ecg-fm-benchmarking/code.")
    parser.add_argument("--ecgcpc-upstream-ckpt", type=Path, default=None, help="Path to ecgcpc_upstream.ckpt.")
    parser.add_argument("--ecgcpc-emb-dir", type=Path, default=None, help="Optional pre-extracted ECG-CPC embeddings.")
    parser.add_argument("--ablation-oof-dir", type=Path, default=None, help="Folder with Table IV 5-fold OOF npz files.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    paths = resolve_data_paths(
        data_root=args.data_dir,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    device = resolve_device(args.device)
    pred_p2_dir = paths.output_dir / "predictions_protocol2"
    pred_comp_dir = paths.output_dir / "predictions_comparators"
    tables_dir = paths.output_dir / "metrics"

    if not args.skip_inference:
        print("[evaluate] 1/3 Running Protocol 2 inference from checkpoints...")
        run_protocol2_inference(
            processed_dir=paths.processed_dir,
            interim_dir=paths.interim_dir,
            eval_concepts_dir=paths.eval_concepts_dir,
            checkpoint_dir=paths.checkpoint_dir,
            output_dir=pred_p2_dir,
            models=PROTOCOL2_MODELS,
            seeds=SEEDS,
            repo_root=REPO_ROOT,
            device=device,
        )

    print("[evaluate] 2/3 Computing Protocol 2 staging, concept, hypothesis, and accuracy metrics...")
    written = evaluate_protocol2(
        predictions_dir=pred_p2_dir,
        interim_dir=paths.interim_dir,
        eval_concepts_dir=paths.eval_concepts_dir,
        tables_dir=tables_dir,
        models=PROTOCOL2_MODELS,
        seeds=SEEDS,
        repo_root=REPO_ROOT,
    )
    print(f"[evaluate] Wrote {len(written)} Protocol 2 metric tables to {tables_dir}")

    if args.include_comparators:
        if not args.skip_inference:
            print("[evaluate] Running Protocol 1 comparator inference from checkpoints...")
            run_comparator_inference(
                processed_dir=paths.processed_dir,
                interim_dir=paths.interim_dir,
                checkpoint_dir=paths.checkpoint_dir,
                output_dir=pred_comp_dir,
                models=args.comparator_models,
                seeds=SEEDS,
                ecgcpc_repo_dir=args.ecgcpc_repo_dir,
                ecgcpc_upstream_ckpt=args.ecgcpc_upstream_ckpt,
                ecgcpc_emb_dir=args.ecgcpc_emb_dir,
                repo_root=REPO_ROOT,
                device=device,
            )
        comp_csv = evaluate_comparators(
            predictions_dir=pred_comp_dir,
            interim_dir=paths.interim_dir,
            tables_dir=tables_dir,
            models=args.comparator_models,
            seeds=SEEDS,
            repo_root=REPO_ROOT,
        )
        print(f"[evaluate] Wrote comparator metrics to {comp_csv}")

    if args.ablation_oof_dir is not None:
        abl_csv = evaluate_ablations(
            ablation_oof_dir=args.ablation_oof_dir,
            tables_dir=tables_dir,
        )
        print(f"[evaluate] Wrote Table IV ablation metrics to {abl_csv}")

    print("[evaluate] 3/3 Evaluation complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
