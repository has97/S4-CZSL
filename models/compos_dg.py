"""ComposDG: Unified parameter-efficient framework for S4-CZSL on frozen CLIP."""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clip_modules import clip_model
from clip_modules.text_encoder import CustomTextEncoder
from clip_modules.tokenization_clip import SimpleTokenizer
from data.superclasses import get_superclasses
from models.adapter import VisualAdapter
from models.fft_film import FFTFiLM, extract_fft_descriptor
from models.rpm import RelationalPromptMixer


class ComposDG(nn.Module):
    """ComposDG model combining:
      1. Role-Specific Query Tokens (Q_a, Q_o) for visual primitive disentanglement,
      2. Superclass-Guided Contrastive Regularization,
      3. Asymmetric Relational Prompt Mixer (RPM),
      4. FFT-FiLM for Fourier-conditioned cross-modal text calibration.
    """

    def __init__(self, dataset, config) -> None:
        super().__init__()
        self.config = config
        self.tokenizer = SimpleTokenizer()

        if not config.clip_arch:
            raise ValueError("A CLIP checkpoint path must be provided via clip_arch / --clip_arch.")
        self.clip = clip_model.load_clip(
            name=config.clip_arch,
            context_length=config.context_length,
        )
        self.dtype = self.clip.dtype

        d_model = self.clip.visual.transformer.width
        embed_dim = self.clip.visual.proj.shape[1]
        self.input_resolution = int(self.clip.visual.input_resolution)

        self.attributes = [a.lower() for a in dataset.attrs]
        self.classes = [o.lower() for o in dataset.objs]
        self.offset = len(self.attributes)

        # --- Superclass Semantic Anchors ---
        attr_supercats, obj_supercats = get_superclasses(config.dataset)
        attr_to_cat = {
            attr: idx
            for idx, cat in enumerate(sorted(attr_supercats.keys()))
            for attr in attr_supercats[cat]
        }
        obj_to_cat = {
            obj: idx
            for idx, cat in enumerate(sorted(obj_supercats.keys()))
            for obj in obj_supercats[cat]
        }
        attr_cat_ids = [attr_to_cat.get(a, 0) for a in self.attributes]
        obj_cat_ids = [obj_to_cat.get(o, 0) for o in self.classes]
        self.register_buffer("attr_cat_ids", torch.tensor(attr_cat_ids, dtype=torch.long))
        self.register_buffer("obj_cat_ids", torch.tensor(obj_cat_ids, dtype=torch.long))

        # --- Freeze CLIP Backbone ---
        for param in self.clip.parameters():
            param.requires_grad = False

        self.text_encoder = CustomTextEncoder(self.clip, self.tokenizer, self.dtype)
        for param in self.text_encoder.parameters():
            param.requires_grad = False

        # --- Soft Prompts ---
        self.attr_dropout = nn.Dropout(getattr(config, "attr_dropout", 0.3))
        token_ids, soft_att_obj, comp_ctx, attr_ctx, obj_ctx = self._construct_soft_prompt()
        self.register_buffer("token_ids", token_ids)

        self.soft_att_obj = nn.Parameter(soft_att_obj)
        self.comp_ctx_vectors = nn.Parameter(comp_ctx)
        self.attr_ctx_vectors = nn.Parameter(attr_ctx)
        self.obj_ctx_vectors = nn.Parameter(obj_ctx)

        # --- Role-Specific Query Tokens (Q_a, Q_o) ---
        self.role_queries = nn.ParameterList([
            nn.Parameter(torch.randn(1, d_model) * 0.02),
            nn.Parameter(torch.randn(1, d_model) * 0.02),
        ])

        # --- Independent Projection Heads ---
        self.comp_proj = nn.Parameter(self.clip.visual.proj.clone())
        self.attr_proj = nn.Parameter((d_model ** -0.5) * torch.randn(d_model, embed_dim))
        self.obj_proj = nn.Parameter((d_model ** -0.5) * torch.randn(d_model, embed_dim))

        # --- Lightweight Intra-Layer Vision Adapters ---
        num_layers = self.clip.visual.transformer.layers
        adapter_dropout = getattr(config, "adapter_dropout", 0.1)
        self.visual_adapters = nn.ModuleList([
            VisualAdapter(d_model, config.reduction_factor, dropout=adapter_dropout)
            for _ in range(2 * num_layers)
        ])

        # --- Asymmetric Relational Prompt Mixer & FFT-FiLM ---
        self.rpm = RelationalPromptMixer(embed_dim)
        self.fft_bands = int(getattr(config, "fft_bands", 4))
        self.fft_noise_std = float(getattr(config, "fft_noise_std", 0.1))
        self.fft_film = FFTFiLM(text_dim=embed_dim, spectral_dim=3 * self.fft_bands)

        # --- Seen Co-occurrence Bipartite Adjacency Matrix ---
        seen_adj = torch.zeros((len(self.attributes), len(self.classes)))
        for attr, obj in dataset.train_pairs:
            seen_adj[dataset.attr2idx[attr], dataset.obj2idx[obj]] = 1.0
        self.register_buffer("seen_adj", seen_adj)

        # --- Learnable Logit Scales ---
        self.comp_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / getattr(config, "comps_temp", 0.07)))
        self.attr_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / getattr(config, "attrs_temp", 0.07)))
        self.obj_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / getattr(config, "objs_temp", 0.07)))

        # --- Pair Index Buffers ---
        train_idx = torch.tensor(
            [[dataset.attr2idx[a], dataset.obj2idx[o]] for a, o in dataset.train_pairs],
            dtype=torch.long,
        )
        all_pair = torch.tensor(
            [[dataset.attr2idx[a], dataset.obj2idx[o]] for a, o in dataset.pairs],
            dtype=torch.long,
        )
        self.register_buffer("train_idx", train_idx, persistent=False)
        self.register_buffer("all_pair", all_pair, persistent=False)

    def _construct_soft_prompt(self):
        device = next(self.clip.parameters()).device
        token_ids = self.tokenizer(
            self.config.prompt_template,
            context_length=self.config.context_length,
        ).to(device)

        tokenized = torch.cat([
            self.tokenizer(tok, context_length=self.config.context_length)
            for tok in self.attributes + self.classes
        ])
        with torch.no_grad():
            orig_embeddings = self.clip.token_embedding(tokenized.to(device))

        soft_att_obj = torch.zeros(
            (len(self.attributes) + len(self.classes), orig_embeddings.size(-1)),
            device=device,
        )
        for idx, rep in enumerate(orig_embeddings):
            eos_idx = tokenized[idx].argmax()
            soft_att_obj[idx] = rep[1:eos_idx].mean(dim=0)

        ctx_init = self.config.ctx_init
        assert isinstance(ctx_init, list) and len(ctx_init) == 3
        n_ctx = [len(ctx.split()) for ctx in ctx_init]

        prompt = self.tokenizer(ctx_init, context_length=self.config.context_length).to(device)
        with torch.no_grad():
            embedding = self.clip.token_embedding(prompt)

        comp_ctx = embedding[0, 1 : 1 + n_ctx[0], :].to(self.clip.dtype)
        attr_ctx = embedding[1, 1 : 1 + n_ctx[1], :].to(self.clip.dtype)
        obj_ctx = embedding[2, 1 : 1 + n_ctx[2], :].to(self.clip.dtype)

        return token_ids, soft_att_obj, comp_ctx, attr_ctx, obj_ctx

    def construct_token_tensors(self, pair_idx: torch.Tensor):
        """Build dynamic prompt token embeddings for (composition, attribute, object) branches."""
        device = self.soft_att_obj.device
        attr_idx, obj_idx = pair_idx[:, 0], pair_idx[:, 1]
        counts = [len(pair_idx), self.offset, len(self.classes)]

        token_tensors = []
        for i in range(self.token_ids.shape[0]):
            ids = self.token_ids[i].repeat(counts[i], 1).to(device)
            token_tensors.append(self.clip.token_embedding(ids).type(self.clip.dtype))

        eos_idx = [int(self.token_ids[i].argmax()) for i in range(self.token_ids.shape[0])]
        soft_att_obj = self.attr_dropout(self.soft_att_obj)

        # Composition branch: [ctx, attr, obj]
        token_tensors[0][:, eos_idx[0] - 2, :] = soft_att_obj[attr_idx].type(self.clip.dtype)
        token_tensors[0][:, eos_idx[0] - 1, :] = soft_att_obj[obj_idx + self.offset].type(self.clip.dtype)
        token_tensors[0][:, 1 : len(self.comp_ctx_vectors) + 1, :] = self.comp_ctx_vectors.type(self.clip.dtype)

        # Attribute branch: [ctx, attr]
        token_tensors[1][:, eos_idx[1] - 1, :] = soft_att_obj[: self.offset].type(self.clip.dtype)
        token_tensors[1][:, 1 : len(self.attr_ctx_vectors) + 1, :] = self.attr_ctx_vectors.type(self.clip.dtype)

        # Object branch: [ctx, obj]
        token_tensors[2][:, eos_idx[2] - 1, :] = soft_att_obj[self.offset :].type(self.clip.dtype)
        token_tensors[2][:, 1 : len(self.obj_ctx_vectors) + 1, :] = self.obj_ctx_vectors.type(self.clip.dtype)

        return token_tensors

    def encode_text_features(
        self,
        pair_idx: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode and L2-normalize (composition, attribute, object) text embeddings."""
        token_tensors = self.construct_token_tensors(pair_idx)

        if chunk_size is not None and token_tensors[0].size(0) > chunk_size:
            chunks = []
            for start in range(0, token_tensors[0].size(0), chunk_size):
                end = start + chunk_size
                chunks.append(self.text_encoder(self.token_ids[0], token_tensors[0][start:end], enable_pos_emb=False))
            t_comp = torch.cat(chunks, dim=0)
        else:
            t_comp = self.text_encoder(self.token_ids[0], token_tensors[0], enable_pos_emb=False)

        t_attr = self.text_encoder(self.token_ids[1], token_tensors[1], enable_pos_emb=False)
        t_obj = self.text_encoder(self.token_ids[2], token_tensors[2], enable_pos_emb=False)

        return (
            F.normalize(t_comp, dim=-1),
            F.normalize(t_attr, dim=-1),
            F.normalize(t_obj, dim=-1),
        )

    def encode_image(self, x: torch.Tensor):
        if x.shape[-2:] != (self.input_resolution, self.input_resolution):
            x = F.interpolate(
                x,
                size=(self.input_resolution, self.input_resolution),
                mode="bicubic",
                align_corners=False,
            )

        z = self.clip.visual.conv1(x)
        f_fft = extract_fft_descriptor(
            z,
            num_bands=self.fft_bands,
            noise_std=self.fft_noise_std,
            training=self.training,
        )

        batch_size = z.size(0)
        z = z.reshape(batch_size, z.size(1), -1).permute(0, 2, 1)
        cls_tok = self.clip.visual.class_embedding.to(z.device, z.dtype).view(1, 1, -1).expand(batch_size, -1, -1)
        z = torch.cat([cls_tok, z], dim=1)
        z = z + self.clip.visual.positional_embedding.to(z.device, z.dtype)

        # Append role-specific query tokens Q_a, Q_o
        attr_q = self.role_queries[0].unsqueeze(0).expand(batch_size, -1, -1)
        obj_q = self.role_queries[1].unsqueeze(0).expand(batch_size, -1, -1)
        z = torch.cat([z, attr_q, obj_q], dim=1)

        z = self.clip.visual.ln_pre(z).permute(1, 0, 2)

        num_blocks = len(self.clip.visual.transformer.resblocks)
        for i_block, block in enumerate(self.clip.visual.transformer.resblocks):
            residual = z
            adapt_attn = self.visual_adapters[i_block](z, add_residual=False)
            normed_z = block.ln_1(z)
            z_attn, _ = block.attn(normed_z, normed_z, normed_z, need_weights=False)
            z = z_attn + adapt_attn + residual

            residual = z
            adapt_ffn = self.visual_adapters[i_block + num_blocks](z, add_residual=False)
            z = block.mlp(block.ln_2(z)) + adapt_ffn + residual

        z = z.permute(1, 0, 2)
        z = self.clip.visual.ln_post(z)

        v_cls = z[:, 0, :] @ self.comp_proj
        v_attr = z[:, -2, :] @ self.attr_proj
        v_obj = z[:, -1, :] @ self.obj_proj
        return v_cls, v_attr, v_obj, f_fft

    @staticmethod
    def supervised_contrastive_loss(
        features: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 0.2,
    ) -> torch.Tensor:
        device = features.device
        batch_size = features.size(0)
        feats = F.normalize(features, dim=1)
        sim = torch.matmul(feats, feats.t()) / temperature
        label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
        self_mask = torch.eye(batch_size, dtype=torch.bool, device=device)
        pos_mask = label_eq & ~self_mask

        sim = sim - sim.max(dim=1, keepdim=True).values
        denom = torch.logsumexp(sim.masked_fill(self_mask, float("-inf")), dim=1)
        log_prob_pos = (sim - denom.unsqueeze(1)) * pos_mask

        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if valid.any():
            return -(log_prob_pos.sum(dim=1)[valid] / pos_counts[valid]).mean()
        return torch.zeros([], device=device)

    def forward(
        self,
        batch,
        text_features: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ):
        img = batch[0]
        v_cls, v_attr, v_obj, f_fft = self.encode_image(img)
        t_comp, t_attr_raw, t_obj_raw = text_features

        # 1. Asymmetric Relational Prompt Mixer
        t_attr, t_obj = self.rpm(t_attr_raw, t_obj_raw, self.seen_adj)

        # 2. Per-instance spectral modulation parameters via FFT-FiLM
        gamma, beta = self.fft_film.get_film_params(f_fft)

        v_cls_norm = F.normalize(v_cls, dim=-1)
        v_attr_norm = F.normalize(v_attr, dim=-1)
        v_obj_norm = F.normalize(v_obj, dim=-1)

        # 3. Cross-modal similarity scoring (exact, memory-efficient)
        score_c = self.fft_film.compute_similarity(v_cls_norm, t_comp, gamma, beta, self.fft_film.gate_c) * self.comp_scale.exp()
        score_a = self.fft_film.compute_similarity(v_attr_norm, t_attr, gamma, beta, self.fft_film.gate_a) * self.attr_scale.exp()
        score_o = self.fft_film.compute_similarity(v_obj_norm, t_obj, gamma, beta, self.fft_film.gate_o) * self.obj_scale.exp()

        if self.training:
            attr_labels = batch[1]
            obj_labels = batch[2]
            pair_labels = batch[3]

            loss_comp = F.cross_entropy(score_c, pair_labels)
            loss_attr = F.cross_entropy(score_a, attr_labels)
            loss_obj = F.cross_entropy(score_o, obj_labels)

            sc_temp = getattr(self.config, "superclass_temp", 0.2)
            cat_attr = self.attr_cat_ids[attr_labels]
            cat_obj = self.obj_cat_ids[obj_labels]
            loss_sc_attr = self.supervised_contrastive_loss(v_attr, cat_attr, temperature=sc_temp)
            loss_sc_obj = self.supervised_contrastive_loss(v_obj, cat_obj, temperature=sc_temp)

            total_loss = (
                getattr(self.config, "comp_loss_weight", 1.0) * loss_comp
                + getattr(self.config, "attr_loss_weight", 1.0) * loss_attr
                + getattr(self.config, "obj_loss_weight", 1.0) * loss_obj
                + getattr(self.config, "superclass_loss_weight", 0.1) * (loss_sc_attr + loss_sc_obj)
            )
            return {
                "loss": total_loss,
                "loss_comp": loss_comp.detach(),
                "loss_attr": loss_attr.detach(),
                "loss_obj": loss_obj.detach(),
                "loss_sc": (loss_sc_attr + loss_sc_obj).detach(),
            }

        # Evaluation: factorized sum over composition, attribute, and object channels
        if getattr(self.config, "open_world", False):
            w_c = getattr(self.config, "ow_comp_fusion_weight", getattr(self.config, "comp_fusion_weight", 1.0))
            w_a = getattr(self.config, "ow_attr_fusion_weight", getattr(self.config, "attr_fusion_weight", 1.0))
            w_o = getattr(self.config, "ow_obj_fusion_weight", getattr(self.config, "obj_fusion_weight", 1.0))
        else:
            w_c = getattr(self.config, "comp_fusion_weight", 1.0)
            w_a = getattr(self.config, "attr_fusion_weight", 1.0)
            w_o = getattr(self.config, "obj_fusion_weight", 1.0)
        pair_scores = (
            w_c * score_c
            + w_a * score_a[:, self.all_pair[:, 0]]
            + w_o * score_o[:, self.all_pair[:, 1]]
        )
        return pair_scores.cpu()
