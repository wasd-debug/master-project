#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mask_engine.py
- Implement the logic for getting hard/soft action masks based on provided CSKG and model predictions.
"""
import numpy as np, json, os, math


class MaskEngine:
    def __init__(self, tech_index_path, matrix_npy_path=None, matrix_csv_path=None,
                 actions_path=None, tech2actions_path=None, constraints_path=None,
                 tau_soft=0.45, tau_hard=0.75):
        self.tm = TransitionModel(tech_index_path, matrix_npy_path, matrix_csv_path)
        self.kg = CSKGOverlay(actions_path, tech2actions_path, constraints_path)
        self.tau_soft = float(tau_soft);
        self.tau_hard = float(tau_hard)

    def _alpha(self, conf):
        # Blend more prior when conf is low
        c = float(conf)
        if c >= self.tau_hard:
            return 0.0
        if c <= self.tau_soft:
            return 1.0
        return (self.tau_hard - c) / (self.tau_hard - self.tau_soft + 1e-12)

    def get_hard_mask(self, state, pred_tid, conf):
        adm = self.kg.admissible_actions(state)
        if pred_tid and conf >= self.tau_hard:
            allowed_set = set(aid for aid, _ in self.kg.tech2actions.get(pred_tid, []))
            adm = [(ok and (self.kg.action_ids[i] in allowed_set)) for i, ok in enumerate(adm)]
        return adm

    def get_soft_weights(self, state, pred_dist_dict, conf, prev_tid=None):
        p_next_from_prev = self.tm.prior_next(prev_tid)
        p_from_model = self.tm.align_dist(pred_dist_dict)
        alpha = self._alpha(conf)
        p_mix = alpha * p_next_from_prev + (1.0 - alpha) * p_from_model
        pri_actions = self.kg.action_support_from_techs(p_mix, self.tm.t2i)
        hard = self.kg.admissible_actions(state)
        pri_actions = np.array([p if h else 0.0 for p, h in zip(pri_actions, hard)], dtype=float)
        s = pri_actions.sum()
        if s == 0:
            allowed_cnt = sum(hard)
            pri_actions = np.array([(1.0 / allowed_cnt if h else 0.0) for h in hard], dtype=float)
        else:
            pri_actions /= s
        return pri_actions.tolist()

    def explain(self, state):
        out = {}
        for a in self.kg.actions:
            aid = a["id"]
            reasons = {"preconditions": [], "blocked_by": []}
            for tok in a.get("preconditions", []):
                reasons["preconditions"].append({"token": tok, "ok": CSKGOverlay._state_has(state, tok)})
            for tok in a.get("hard_block_if", []):
                if self._state_has(state, tok):
                    reasons["blocked_by"].append({"type": "action.hard_block_if", "token": tok})
            for rule in self.kg.constraints.get("hard", []):
                expr = rule.get("expr", "")
                ctx = {k: v for k, v in state.items()}
                ctx["action"] = aid
                try:
                    if bool(eval(expr, {"__builtins__": {}}, ctx)):
                        reasons["blocked_by"].append({"type": "global.hard", "expr": expr})
                except Exception as e:
                    reasons["blocked_by"].append({"type": "global.hard_error", "expr": expr, "error": str(e)})
            out[aid] = reasons
        return out
