"""Standard CZSL evaluator supporting Closed-World and Open-World protocols."""

import numpy as np
import torch


class Evaluator:
    """Computes Seen (S), Unseen (U), Harmonic Mean (HM), and AUC across bias sweeps."""

    def __init__(self, dset) -> None:
        self.dset = dset

        pairs = [(dset.attr2idx[attr], dset.obj2idx[obj]) for attr, obj in dset.pairs]
        self.pairs = torch.LongTensor(pairs)

        if dset.phase == "train":
            test_pair_set = set(dset.train_pairs)
        elif dset.phase == "val":
            test_pair_set = set(dset.val_pairs + dset.train_pairs)
        else:
            test_pair_set = set(dset.test_pairs + dset.train_pairs)

        if dset.open_world:
            closed_mask = [True for _ in dset.pairs]
        else:
            closed_mask = [pair in test_pair_set for pair in dset.pairs]
        self.closed_mask = torch.BoolTensor(closed_mask)

        seen_pair_set = set(dset.train_pairs)
        self.seen_mask = torch.BoolTensor([pair in seen_pair_set for pair in dset.pairs])

    def _top_predictions(self, scores: torch.Tensor, bias: float, topk: int):
        biased = scores.clone()
        biased[:, ~self.seen_mask] += bias
        biased[:, ~self.closed_mask] = -1e10
        _, pair_pred = biased.topk(topk, dim=1)
        pair_pred = pair_pred.contiguous().view(-1)
        attr_pred = self.pairs[pair_pred][:, 0].view(-1, topk)
        obj_pred = self.pairs[pair_pred][:, 1].view(-1, topk)
        return attr_pred, obj_pred

    def evaluate(
        self,
        all_scores: torch.Tensor,
        attr_truth: torch.Tensor,
        obj_truth: torch.Tensor,
        pair_truth: torch.Tensor,
        bias: float = 1e3,
        topk: int = 1,
    ) -> dict:
        attr_truth = attr_truth.to("cpu")
        obj_truth = obj_truth.to("cpu")
        pair_truth = pair_truth.to("cpu")
        all_scores = all_scores.to("cpu")

        seen_ind = torch.LongTensor([
            i for i, p in enumerate(pair_truth) if self.seen_mask[p]
        ])
        unseen_ind = torch.LongTensor([
            i for i, p in enumerate(pair_truth) if not self.seen_mask[p]
        ])

        def _process(preds):
            attr_match = (attr_truth.unsqueeze(1).repeat(1, topk) == preds[0]).max(1)[0].float()
            obj_match = (obj_truth.unsqueeze(1).repeat(1, topk) == preds[1]).max(1)[0].float()
            match = (attr_match * obj_match).float()
            seen_match = match[seen_ind]
            unseen_match = match[unseen_ind]
            return attr_match, obj_match, match, seen_match, unseen_match

        closed_preds = self._top_predictions(all_scores, bias=bias, topk=topk)
        attr_m, obj_m, match, seen_m, unseen_m = _process(closed_preds)

        # Bias sweep for U-S curve & AUC
        correct_scores = all_scores[torch.arange(all_scores.shape[0]), pair_truth][unseen_ind]
        max_seen_scores = all_scores[unseen_ind][:, self.seen_mask].topk(topk, dim=1)[0][:, topk - 1]
        unseen_score_diff = max_seen_scores - correct_scores

        correct_unseen_diff = unseen_score_diff[unseen_m.bool()] - 1e-4
        correct_unseen_diff = torch.sort(correct_unseen_diff)[0]
        magic_binsize = 20
        bias_skip = max(len(correct_unseen_diff) // magic_binsize, 1)
        bias_list = correct_unseen_diff[::bias_skip]

        seen_accs, unseen_accs = [], []
        for b in bias_list:
            preds = self._top_predictions(all_scores, bias=float(b), topk=topk)
            _, _, _, s_m, u_m = _process(preds)
            seen_accs.append(float(s_m.mean()))
            unseen_accs.append(float(u_m.mean()))

        seen_accs.append(float(seen_m.mean()))
        unseen_accs.append(float(unseen_m.mean()))

        seen_arr = np.array(seen_accs)
        unseen_arr = np.array(unseen_accs)
        auc = float(np.trapz(seen_arr, unseen_arr))

        denom = seen_arr + unseen_arr
        hm_curve = np.where(denom > 0, (2.0 * seen_arr * unseen_arr) / np.maximum(denom, 1e-12), 0.0)
        best_idx = int(np.argmax(hm_curve))
        best_bias = float(bias) if best_idx == len(bias_list) else float(bias_list[best_idx])

        return {
            "attr_acc": float(attr_m.mean()),
            "obj_acc": float(obj_m.mean()),
            "closed_match": float(match.mean()),
            "best_seen": float(np.max(seen_arr)),
            "best_unseen": float(np.max(unseen_arr)),
            "best_hm": float(hm_curve[best_idx]),
            "hm_seen": float(seen_arr[best_idx]),
            "hm_unseen": float(unseen_arr[best_idx]),
            "AUC": auc,
            "biasterm": best_bias,
        }


def apply_feasibility_threshold(
    logits: torch.Tensor,
    seen_mask: torch.Tensor,
    feasibility: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Filter infeasible unseen pairs in Open-World CZSL."""
    valid_mask = (feasibility >= threshold) | (seen_mask > 0)
    return logits.masked_fill(~valid_mask.unsqueeze(0), -1e10)
