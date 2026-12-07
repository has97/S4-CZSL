"""Compositional Zero-Shot Learning dataset with stylistic domain support."""

from itertools import product
from os.path import join as ospj
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms


NORM_STATS: Dict[str, Tuple[List[float], List[float]]] = {
    "imagenet": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    "clip": ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
}

DOMAIN_DIR_ALIASES: Dict[str, str] = {
    "natural": "images",
    "photo": "images",
    "images": "images",
    "painting": "images_painting_new",
    "cartoon": "images_cartoon_new",
}


class ImageLoader:
    """Loads RGB images relative to a domain directory."""

    def __init__(self, root: str) -> None:
        self.root_dir = root

    def __call__(self, img_path: str) -> Image.Image:
        return Image.open(ospj(self.root_dir, img_path)).convert("RGB")


class CompositionDataset(Dataset):
    """CZSL dataset supporting single-source stylistic shifts (Natural/Painting/Cartoon).

    Keeps the official compositional split and primitive labels fixed while
    switching the underlying visual rendering domain.
    """

    def __init__(
        self,
        root: str,
        phase: str,
        dataset: str = "utzappos",
        split: str = "compositional-split-natural",
        norm_family: str = "clip",
        domain: str = "natural",
        open_world: bool = False,
        train_only: bool = True,
        subset: bool = False,
        return_images: bool = False,
    ) -> None:
        super().__init__()
        self.root = root
        self.phase = phase
        self.dataset = dataset
        self.split = split
        self.norm_family = norm_family
        self.domain = (domain or "natural").lower()
        self.open_world = open_world
        self.train_only = train_only
        self.return_images = return_images

        (
            self.attrs,
            self.objs,
            self.pairs,
            self.train_pairs,
            self.val_pairs,
            self.test_pairs,
        ) = self._parse_split()
        self.train_data, self.val_data, self.test_data = self._load_metadata()

        self.full_pairs = list(product(self.attrs, self.objs))
        self.attr2idx = {attr: idx for idx, attr in enumerate(self.attrs)}
        self.obj2idx = {obj: idx for idx, obj in enumerate(self.objs)}

        if self.open_world:
            self.pairs = self.full_pairs

        self.all_pair2idx = {pair: idx for idx, pair in enumerate(self.pairs)}
        if self.train_only and self.phase == "train":
            self.pair2idx = {pair: idx for idx, pair in enumerate(self.train_pairs)}
        else:
            self.pair2idx = {pair: idx for idx, pair in enumerate(self.pairs)}

        if self.phase == "train":
            self.data = self.train_data
        elif self.phase == "val":
            self.data = self.val_data
        elif self.phase == "test":
            self.data = self.test_data
        else:
            raise ValueError(f"Invalid phase {self.phase!r}; expected train, val, or test.")

        if subset:
            indices = np.arange(len(self.data))
            indices = indices[:: max(1, len(indices) // 1000)]
            self.data = [self.data[i] for i in indices]

        if norm_family not in NORM_STATS:
            raise ValueError(f"Unknown norm_family {norm_family!r}; expected one of {list(NORM_STATS)}")
        self._norm_values = NORM_STATS[norm_family]
        self.set_image_size(224)

        image_dir = self.resolve_image_dir(self.root, self.domain)
        print(f"[{self.dataset} | {self.phase}] Loading domain '{self.domain}' from {image_dir}")
        self.loader = ImageLoader(str(image_dir))

        if self.open_world:
            seen_set = set(self.train_pairs)
            self.seen_mask = torch.tensor(
                [1.0 if pair in seen_set else 0.0 for pair in self.pairs],
                dtype=torch.float32,
            )

    def set_image_size(self, image_size: int) -> None:
        """Update image resize transform to match the CLIP backbone resolution."""
        mean, std = self._norm_values
        self.image_size = int(image_size)
        self.transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    @staticmethod
    def resolve_image_dir(root: str, domain: str) -> Path:
        root_path = Path(root).expanduser()
        dirname = DOMAIN_DIR_ALIASES.get(domain, domain)
        path = Path(dirname) if Path(str(dirname)).is_absolute() else root_path / str(dirname)
        if not path.is_dir():
            available = ", ".join(sorted(p.name for p in root_path.glob("images*") if p.is_dir()))
            raise FileNotFoundError(
                f"Domain '{domain}' resolved to '{path}', which does not exist. "
                f"Available image directories: {available or 'none'}"
            )
        return path

    def _parse_split(self):
        def read_pairs(path: str):
            with open(path, "r", encoding="utf-8") as handle:
                lines = [line.strip() for line in handle if line.strip()]
            pairs = [tuple(line.split()) for line in lines]
            pairs = [p for p in pairs if len(p) == 2]
            attrs, objs = zip(*pairs) if pairs else ([], [])
            return attrs, objs, pairs

        split_dir = ospj(self.root, self.split)
        tr_attrs, tr_objs, tr_pairs = read_pairs(ospj(split_dir, "train_pairs.txt"))
        vl_attrs, vl_objs, vl_pairs = read_pairs(ospj(split_dir, "val_pairs.txt"))
        ts_attrs, ts_objs, ts_pairs = read_pairs(ospj(split_dir, "test_pairs.txt"))

        all_attrs = sorted(set(tr_attrs + vl_attrs + ts_attrs))
        all_objs = sorted(set(tr_objs + vl_objs + ts_objs))
        all_pairs = sorted(set(tr_pairs + vl_pairs + ts_pairs))
        return all_attrs, all_objs, all_pairs, tr_pairs, vl_pairs, ts_pairs

    def _load_metadata(self):
        metadata = torch.load(ospj(self.root, f"metadata_{self.split}.t7"), map_location="cpu")
        valid_pairs = set(self.pairs)
        train_data, val_data, test_data = [], [], []
        for entry in metadata:
            image = entry["image"]
            attr = entry["attr"]
            obj = entry["obj"]
            settype = entry.get("set", entry.get("settype", "NA"))
            if attr == "NA" or (attr, obj) not in valid_pairs or settype == "NA":
                continue
            sample = (image, attr, obj)
            if settype == "train":
                train_data.append(sample)
            elif settype == "val":
                val_data.append(sample)
            else:
                test_data.append(sample)
        return train_data, val_data, test_data

    def __getitem__(self, index: int):
        img_path, attr, obj = self.data[index]
        img = self.transform(self.loader(img_path))
        attr_idx = self.attr2idx[attr]
        obj_idx = self.obj2idx[obj]
        pair_idx = self.pair2idx[(attr, obj)]
        if self.return_images:
            return img, attr_idx, obj_idx, pair_idx, img_path
        return img, attr_idx, obj_idx, pair_idx

    def __len__(self) -> int:
        return len(self.data)
