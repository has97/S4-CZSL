"""Evaluation entry point for ComposDG (Closed-World & Open-World S4-CZSL)."""

import json
import os
from os.path import join as ospj

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import CompositionDataset
from models.compos_dg import ComposDG
from models.evaluator import Evaluator, apply_feasibility_threshold
from utils.checkpoint import load_checkpoint
from utils.config import build_parser, load_config
from utils.distributed import seed_everything


@torch.no_grad()
def predict_logits(
    model: ComposDG,
    dataloader: DataLoader,
    device: torch.device,
    text_batch_size: int = 1024,
):
    model.eval()
    text_features = model.encode_text_features(model.all_pair, chunk_size=text_batch_size)

    all_preds, all_attr_gt, all_obj_gt, all_pair_gt = [], [], [], []
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        batch = [x.to(device, non_blocking=True) for x in batch]
        preds = model(batch, text_features=text_features)
        all_preds.append(preds)
        all_attr_gt.append(batch[1].cpu())
        all_obj_gt.append(batch[2].cpu())
        all_pair_gt.append(batch[3].cpu())

    return (
        torch.cat(all_preds, dim=0),
        torch.cat(all_attr_gt),
        torch.cat(all_obj_gt),
        torch.cat(all_pair_gt),
    )


def calibrate_open_world_threshold(
    model: ComposDG,
    valset: CompositionDataset,
    feasibility: torch.Tensor,
    device: torch.device,
    batch_size: int,
    workers: int,
    bias: float,
    topk: int,
    trials: int,
    text_batch_size: int,
) -> float:
    """Select the Open-World feasibility threshold on the source-domain validation set."""
    valloader = DataLoader(
        valset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    evaluator = Evaluator(valset)
    logits, attr_gt, obj_gt, pair_gt = predict_logits(model, valloader, device, text_batch_size)

    seen_mask = valset.seen_mask.cpu()
    min_f = float((feasibility + seen_mask * 10.0).min())
    max_f = float((feasibility - seen_mask * 10.0).max())
    thresholds = np.linspace(min_f, max_f, num=trials)

    best_auc, best_th = -1.0, float(thresholds[0])
    for th in thresholds:
        filtered = apply_feasibility_threshold(logits, seen_mask, feasibility, float(th))
        stats = evaluator.evaluate(filtered, attr_gt, obj_gt, pair_gt, bias=bias, topk=topk)
        if stats["AUC"] > best_auc:
            best_auc = stats["AUC"]
            best_th = float(th)

    print(f"[Open-World] Calibrated threshold on source val: th={best_th:.4f} (Val AUC={100 * best_auc:.2f})")
    return best_th


def main() -> None:
    parser = build_parser()
    args = load_config(parser.parse_args())
    seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    target_domain = args.target_domain or args.source_domain
    data_path = ospj(args.data_root, args.data_dir)

    trainset = CompositionDataset(
        root=data_path,
        phase="train",
        dataset=args.dataset,
        split=args.splitname,
        norm_family=args.norm_family,
        domain=args.source_domain,
        open_world=args.open_world,
        train_only=args.train_only,
        subset=args.subset,
    )
    testset = CompositionDataset(
        root=data_path,
        phase=args.test_set,
        dataset=args.dataset,
        split=args.splitname,
        norm_family=args.norm_family,
        domain=target_domain,
        open_world=args.open_world,
        train_only=False,
        subset=args.subset,
    )

    model = ComposDG(trainset, args).to(device)
    trainset.set_image_size(model.input_resolution)
    testset.set_image_size(model.input_resolution)

    ckpt_path = args.checkpoint or ospj(args.output_dir, args.name, "ckpt_best_auc.pt")
    load_checkpoint(model, ckpt_path, strict=True)
    model.eval()

    threshold = args.threshold
    feasibility = None
    if args.open_world and args.feasibility_path and args.feasibility_path.lower() != "none":
        if not os.path.isfile(args.feasibility_path):
            raise FileNotFoundError(
                f"Open-World feasibility file not found: {args.feasibility_path!r}"
            )
        feasibility = torch.load(args.feasibility_path, map_location="cpu")["feasibility"].float()

        if threshold is None:
            cache_path = ospj(os.path.dirname(os.path.abspath(ckpt_path)), f"ow_threshold_{args.source_domain}.json")
            if os.path.isfile(cache_path):
                with open(cache_path, "r", encoding="utf-8") as handle:
                    threshold = float(json.load(handle)["threshold"])
                print(f"[Open-World] Loaded cached source-val threshold: th={threshold:.4f} from {cache_path}")
            else:
                valset = CompositionDataset(
                    root=data_path,
                    phase="val",
                    dataset=args.dataset,
                    split=args.splitname,
                    norm_family=args.norm_family,
                    domain=args.source_domain,
                    open_world=True,
                    train_only=False,
                    subset=args.subset,
                )
                valset.set_image_size(model.input_resolution)
                threshold = calibrate_open_world_threshold(
                    model=model,
                    valset=valset,
                    feasibility=feasibility,
                    device=device,
                    batch_size=args.test_batch_size,
                    workers=args.workers,
                    bias=args.bias,
                    topk=args.topk,
                    trials=args.threshold_trials,
                    text_batch_size=args.text_batch_size,
                )
                with open(cache_path, "w", encoding="utf-8") as handle:
                    json.dump({"source_domain": args.source_domain, "threshold": threshold}, handle, indent=2)

    testloader = DataLoader(
        testset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    evaluator = Evaluator(testset)
    logits, attr_gt, obj_gt, pair_gt = predict_logits(model, testloader, device, args.text_batch_size)

    if args.open_world and feasibility is not None:
        logits = apply_feasibility_threshold(logits, testset.seen_mask.cpu(), feasibility, float(threshold))

    stats = evaluator.evaluate(logits, attr_gt, obj_gt, pair_gt, bias=args.bias, topk=args.topk)

    setting = "OW" if args.open_world else "CW"
    print(
        f"[{args.dataset} | {setting} | {args.source_domain} -> {target_domain}] "
        f"S: {100 * stats['best_seen']:.2f} | U: {100 * stats['best_unseen']:.2f} | "
        f"HM: {100 * stats['best_hm']:.2f} | AUC: {100 * stats['AUC']:.2f}",
        flush=True,
    )

    if args.results_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_file)), exist_ok=True)
        report = {
            "dataset": args.dataset,
            "backbone": args.clip_model or os.path.basename(args.clip_arch),
            "setting": setting,
            "source_domain": args.source_domain,
            "target_domain": target_domain,
            "split": args.test_set,
            "checkpoint": os.path.abspath(ckpt_path),
            "open_world_threshold": threshold,
            "metrics": {k: float(v) for k, v in stats.items()},
        }
        with open(args.results_file, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"Saved results to {args.results_file}")


if __name__ == "__main__":
    main()
