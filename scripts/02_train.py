#!/usr/bin/env python3
"""Train SpecSleep, SpecSleep-lr-high, CNN-BiGRU+EDR, or Table IV ablations.

Usage examples:
    # 5-seed final training on all 831 CinC 2018 development recordings
    python scripts/02_train.py --mode final --model specsleep --seeds 0 1 2 3 4

    # 5-fold cross-validation (or quick smoke test with 1 fold, 1 seed, 2 epochs)
    python scripts/02_train.py --mode cv --model specsleep --folds 0 --seeds 0 --max-epochs 2
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.data.dataset import get_fold_splits, load_dev_nights  # noqa: E402
from specsleep.models.cnn_bigru_edr import CnnBiGruEdrConfig, CnnBiGruEdrModel  # noqa: E402
from specsleep.models.specsleep_model import SpecSleepConfig, SpecSleepModel  # noqa: E402
from specsleep.train.trainer import (  # noqa: E402
    TrainConfig,
    resolve_device,
    train_cv_fold,
    train_final_model,
)
from specsleep.utils.paths import resolve_data_paths  # noqa: E402

PRIMARY_MODELS: tuple[str, ...] = ("specsleep", "specsleep_lr_high", "cnn_bigru_edr")
ABLATION_MODELS: tuple[str, ...] = (
    "no_eeg",
    "no_edr",
    "no_residual",
    "free_residual",
    "delta_only",
    "mse",
)


def _deep_update(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_model_yaml(model_name: str) -> dict[str, Any]:
    """Load YAML configuration for a primary model or Table IV ablation variant."""
    if model_name in PRIMARY_MODELS:
        return yaml.safe_load((REPO_ROOT / "configs" / f"{model_name}.yaml").read_text(encoding="utf-8"))
    if model_name in ABLATION_MODELS:
        abl_cfg = yaml.safe_load((REPO_ROOT / "configs" / "ablations.yaml").read_text(encoding="utf-8"))
        base = yaml.safe_load((REPO_ROOT / abl_cfg["base_config"]).read_text(encoding="utf-8"))
        merged = _deep_update(base, abl_cfg["variants"][model_name]["overrides"])
        merged["model_name"] = model_name
        return merged
    raise ValueError(f"Unsupported model {model_name!r}")


def build_model_factory(model_name: str, cfg: dict[str, Any]):
    if model_name == "cnn_bigru_edr":
        mcfg = CnnBiGruEdrConfig(**cfg["backbone"])
        return lambda: CnnBiGruEdrModel(mcfg)
    mcfg_s = SpecSleepConfig.from_yaml_dict(cfg)
    return lambda: SpecSleepModel(mcfg_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train SpecSleep models on CinC 2018 dev.")
    parser.add_argument("--mode", choices=("cv", "final"), default="cv")
    parser.add_argument(
        "--model",
        required=True,
        choices=(*PRIMARY_MODELS, *ABLATION_MODELS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--save-oof", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    paths = resolve_data_paths(
        data_root=args.data_dir,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    cfg = load_model_yaml(args.model)
    tr = cfg["training"]
    loss_cfg = cfg.get("loss", {})
    use_resp = bool(cfg["backbone"].get("use_resp", True))
    device = resolve_device(args.device)

    print(f"[train] Loading CinC 2018 development cohort (831 subjects) from {paths.data_root}...")
    dev_df, nights_map, resp_map, concept_map = load_dev_nights(
        processed_dir=paths.processed_dir,
        interim_dir=paths.interim_dir,
        dev_concepts_dir=paths.dev_concepts_dir if args.model != "cnn_bigru_edr" else None,
        repo_root=REPO_ROOT,
    )
    factory = build_model_factory(args.model, cfg)
    resp_in = resp_map if use_resp else None
    concept_in = concept_map if args.model != "cnn_bigru_edr" else None

    results: list[dict[str, Any]] = []
    if args.mode == "cv":
        max_ep = int(args.max_epochs) if args.max_epochs is not None else int(tr.get("max_epochs", 60))
        pat = int(args.patience) if args.patience is not None else int(tr.get("patience", 10))
        for seed in args.seeds:
            for fold in args.folds:
                tr_ids, va_ids = get_fold_splits(dev_df, val_fold=int(fold))
                tr_nights = [nights_map[r] for r in tr_ids]
                va_nights = [nights_map[r] for r in va_ids]
                tcfg = TrainConfig(
                    model_name=args.model,
                    seed=int(seed),
                    val_fold=int(fold),
                    batch_size=int(tr["batch_size"]),
                    max_epochs=max_ep,
                    patience=pat,
                    lr=float(tr["lr"]),
                    weight_decay=float(tr["weight_decay"]),
                    lambda_c=float(loss_cfg.get("lambda_c", 0.0)),
                    lambda_r=float(loss_cfg.get("lambda_r", 0.0)),
                    grad_clip=float(tr.get("grad_clip", 1.0)),
                    use_amp=bool(tr.get("use_amp", True)),
                )
                oof_path = (
                    paths.output_dir / "oof" / args.model / f"seed{seed}" / f"fold{fold}.npz"
                    if args.save_oof
                    else None
                )
                res = train_cv_fold(
                    model_factory=factory,
                    train_nights=tr_nights,
                    val_nights=va_nights,
                    resp_map=resp_in,
                    concept_map=concept_in,
                    config=tcfg,
                    oof_out_path=oof_path,
                    device=device,
                )
                results.append(res)
                print(
                    f"[train][cv] {args.model} seed={seed} fold={fold} | "
                    f"best_ep={res['best_epoch']} val_kappa4={res['val_kappa4_mean']:.4f} "
                    f"T5={res['temperature5']:.4f} ({res['train_seconds']:.1f}s)",
                    flush=True,
                )
    else:
        if args.model not in PRIMARY_MODELS:
            raise ValueError(f"Final full-dev training is defined only for {PRIMARY_MODELS}")
        n_epochs = int(args.max_epochs) if args.max_epochs is not None else int(cfg["n_epochs"])
        all_nights = [nights_map[r] for r in sorted(nights_map.keys())]
        for seed in args.seeds:
            tcfg = TrainConfig(
                model_name=args.model,
                seed=int(seed),
                batch_size=int(tr["batch_size"]),
                max_epochs=n_epochs,
                lr=float(tr["lr"]),
                weight_decay=float(tr["weight_decay"]),
                lambda_c=float(loss_cfg.get("lambda_c", 0.0)),
                lambda_r=float(loss_cfg.get("lambda_r", 0.0)),
                grad_clip=float(tr.get("grad_clip", 1.0)),
                use_amp=bool(tr.get("use_amp", True)),
                temperature5=float(cfg["temperature5"]),
            )
            ck_path = paths.checkpoint_dir / "protocol2" / args.model / f"seed{seed}" / "model.pt"
            res = train_final_model(
                model_factory=factory,
                dev_nights=all_nights,
                resp_map=resp_in,
                concept_map=concept_in,
                config=tcfg,
                n_epochs=n_epochs,
                checkpoint_path=ck_path,
                device=device,
            )
            results.append(res)
            print(
                f"[train][final] {args.model} seed={seed} | epochs={n_epochs} "
                f"loss={res['last_loss']:.4f} ({res['train_seconds']:.1f}s) -> {ck_path}",
                flush=True,
            )

    summary_path = paths.output_dir / f"train_summary_{args.mode}_{args.model}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
