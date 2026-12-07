"""Seeding and distributed training utilities."""

import os
import random
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = True


def is_dist_avail_and_initialized() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist_avail_and_initialized() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed(args) -> torch.device:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ.get("LOCAL_RANK", 0))
        args.distributed = True
        torch.cuda.set_device(args.gpu)
        dist.init_process_group(
            backend="nccl",
            init_method=args.dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )
        dist.barrier()
        return torch.device(f"cuda:{args.gpu}")

    args.distributed = False
    args.rank = 0
    args.world_size = 1
    args.gpu = 0
    return torch.device(args.device if torch.cuda.is_available() else "cpu")
