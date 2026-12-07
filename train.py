"""Training entry point for ComposDG under the S4-CZSL protocol."""

import csv
import os
from os.path import join as ospj
import time

import torch
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from data.dataset import CompositionDataset
from models.compos_dg import ComposDG
from models.evaluator import Evaluator
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import build_parser, load_config, save_config
from utils.distributed import init_distributed, is_main_process, seed_everything


def train_one_epoch(
    epoch: int,
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    device: torch.device,
    log_interval: int = 100,
) -> float:
    model.train()
    base_model = model.module if hasattr(model, "module") else model
    running_loss = 0.0

    for step, batch in enumerate(dataloader):
        batch = [x.to(device, non_blocking=True) for x in batch]
        text_features = base_model.encode_text_features(base_model.train_idx)

        outputs = model(batch, text_features=text_features)
        loss = outputs["loss"]

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if is_main_process() and (step % log_interval == 0):
            print(
                f"Epoch {epoch} | Step {step:4d}/{len(dataloader)} | "
                f"Total: {loss.item():.4f} | Comp: {outputs['loss_comp'].item():.4f} | "
                f"Attr: {outputs['loss_attr'].item():.4f} | Obj: {outputs['loss_obj'].item():.4f} | "
                f"SC: {outputs['loss_sc'].item():.4f}",
                flush=True,
            )

    return running_loss / max(len(dataloader), 1)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    evaluator: Evaluator,
    device: torch.device,
    bias: float = 1e3,
    topk: int = 1,
    text_batch_size: int = 1024,
) -> dict:
    model.eval()
    base_model = model.module if hasattr(model, "module") else model
    text_features = base_model.encode_text_features(base_model.all_pair, chunk_size=text_batch_size)

    all_preds, all_attr_gt, all_obj_gt, all_pair_gt = [], [], [], []
    for batch in tqdm(dataloader, desc="Validating", leave=False):
        batch = [x.to(device, non_blocking=True) for x in batch]
        preds = model(batch, text_features=text_features)
        all_preds.append(preds)
        all_attr_gt.append(batch[1].cpu())
        all_obj_gt.append(batch[2].cpu())
        all_pair_gt.append(batch[3].cpu())

    return evaluator.evaluate(
        all_scores=torch.cat(all_preds, dim=0),
        attr_truth=torch.cat(all_attr_gt),
        obj_truth=torch.cat(all_obj_gt),
        pair_truth=torch.cat(all_pair_gt),
        bias=bias,
        topk=topk,
    )


def main() -> None:
    parser = build_parser()
    args = load_config(parser.parse_args())
    device = init_distributed(args)
    seed_everything(args.seed)

    run_dir = ospj(args.output_dir, args.name)
    if is_main_process():
        os.makedirs(run_dir, exist_ok=True)
        save_config(args, run_dir)
        print(f"Run directory: {run_dir}")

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
    valset = CompositionDataset(
        root=data_path,
        phase="val",
        dataset=args.dataset,
        split=args.splitname,
        norm_family=args.norm_family,
        domain=args.source_domain,
        open_world=args.open_world,
        train_only=False,
        subset=args.subset,
    )

    model = ComposDG(trainset, args).to(device)
    trainset.set_image_size(model.input_resolution)
    valset.set_image_size(model.input_resolution)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    if is_main_process():
        print(
            f"Model initialized | Trainable params: {n_trainable:,} / {total_params:,} "
            f"({100.0 * n_trainable / total_params:.2f}%)"
        )

    optimizer = optim.Adam(trainable_params, lr=args.lr, weight_decay=args.wd)

    start_epoch = 0
    if args.checkpoint:
        ckpt = load_checkpoint(model, args.checkpoint, strict=True)
        start_epoch = int(ckpt.get("epoch", -1)) + 1

    if args.distributed:
        sampler = DistributedSampler(trainset, shuffle=True, drop_last=False)
        trainloader = DataLoader(
            trainset,
            batch_size=args.batch_size,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=True,
        )
        model = DDP(model, device_ids=[args.gpu], output_device=args.gpu, find_unused_parameters=True)
    else:
        trainloader = DataLoader(
            trainset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=True,
        )

    valloader = DataLoader(
        valset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    evaluator = Evaluator(valset)

    best_auc, best_hm = -1.0, -1.0
    log_csv = ospj(run_dir, "train_log.csv")

    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.time()
        if args.distributed:
            trainloader.sampler.set_epoch(epoch)

        train_loss = train_one_epoch(
            epoch=epoch,
            model=model,
            dataloader=trainloader,
            optimizer=optimizer,
            device=device,
            log_interval=args.log_interval,
        )

        if is_main_process() and ((epoch + 1) % args.eval_val_every == 0):
            stats = validate(
                model=model,
                dataloader=valloader,
                evaluator=evaluator,
                device=device,
                bias=args.bias,
                topk=args.topk,
                text_batch_size=args.text_batch_size,
            )
            elapsed = time.time() - t0
            print(
                f"[Epoch {epoch:02d}] Loss: {train_loss:.4f} | "
                f"Val S: {100 * stats['best_seen']:.2f} | U: {100 * stats['best_unseen']:.2f} | "
                f"HM: {100 * stats['best_hm']:.2f} | AUC: {100 * stats['AUC']:.2f} | "
                f"Time: {elapsed:.1f}s",
                flush=True,
            )

            if stats["AUC"] > best_auc:
                best_auc = stats["AUC"]
                save_checkpoint(model, ospj(run_dir, "ckpt_best_auc.pt"), epoch, stats)
                print(f"  -> New best Val AUC: {100 * best_auc:.2f}")

            if stats["best_hm"] > best_hm:
                best_hm = stats["best_hm"]
                save_checkpoint(model, ospj(run_dir, "ckpt_best_hm.pt"), epoch, stats)
                print(f"  -> New best Val HM:  {100 * best_hm:.2f}")

            row = {"epoch": epoch, "train_loss": train_loss, **stats}
            write_header = not os.path.exists(log_csv)
            with open(log_csv, "a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                if write_header:
                    writer.writeheader()
                writer.writerow(row)

    if is_main_process():
        print(f"Training complete | Best Val HM: {100 * best_hm:.2f} | Best Val AUC: {100 * best_auc:.2f}")


if __name__ == "__main__":
    main()
