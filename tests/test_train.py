"""
Tests for src/alm/train.py — the training utilities.

What we guard against (things that would silently ruin a real, expensive run):
  - Weight decay leaking onto norms/biases (would degrade training quietly).
  - A broken LR schedule (no warmup → early divergence; wrong decay floor →
    frozen or exploding late training).
  - A checkpoint that doesn't actually restore state (the whole point of
    resumability must be proven — an untested save/load is worthless).

All tests use a tiny model so the suite stays fast on CPU.
"""

import math

import torch
import pytest

from alm.config import ModelConfig
from alm.model import ALM
from alm.train import (
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


@pytest.fixture(scope="module")
def tiny_model():
    cfg = ModelConfig(
        n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
        d_ff=128, vocab_size=256, max_seq_len=64,
    )
    return ALM(cfg)


# ── Optimizer param grouping ─────────────────────────────────────────────────


class TestOptimizer:
    def test_two_param_groups(self, tiny_model):
        opt = build_optimizer(tiny_model, lr=3e-4, weight_decay=0.1)
        assert len(opt.param_groups) == 2

    def test_decay_only_on_matrices(self, tiny_model):
        opt = build_optimizer(tiny_model, lr=3e-4, weight_decay=0.1)
        decay_group = next(g for g in opt.param_groups if g["weight_decay"] > 0)
        no_decay_group = next(g for g in opt.param_groups if g["weight_decay"] == 0)
        # Every decayed tensor is 2-D+; every non-decayed tensor is 1-D.
        assert all(p.dim() >= 2 for p in decay_group["params"])
        assert all(p.dim() == 1 for p in no_decay_group["params"])

    def test_no_decay_group_holds_the_norms(self, tiny_model):
        # tiny_model has 2 blocks × 2 RMSNorm + 1 final = 5 norm gains (1-D).
        opt = build_optimizer(tiny_model, lr=3e-4, weight_decay=0.1)
        no_decay_group = next(g for g in opt.param_groups if g["weight_decay"] == 0)
        assert len(no_decay_group["params"]) == 5

    def test_all_params_accounted_for(self, tiny_model):
        opt = build_optimizer(tiny_model, lr=3e-4, weight_decay=0.1)
        n_in_opt = sum(len(g["params"]) for g in opt.param_groups)
        n_total = sum(1 for _ in tiny_model.parameters())
        assert n_in_opt == n_total


# ── LR schedule shape ────────────────────────────────────────────────────────


class TestScheduler:
    def _make(self, warmup=10, max_steps=100, min_lr_ratio=0.1, lr=1.0):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)
        sched = build_scheduler(opt, warmup, max_steps, min_lr_ratio)
        return opt, sched

    def test_warmup_rises_from_near_zero_to_peak(self):
        opt, sched = self._make(warmup=10, max_steps=100)
        lrs = []
        for _ in range(10):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step(); sched.step()
        # First LR is small (1/warmup of peak), climbing monotonically to peak.
        assert lrs[0] < lrs[-1]
        assert lrs[0] == pytest.approx(1.0 / 10, rel=1e-6)
        assert all(lrs[i] <= lrs[i + 1] for i in range(len(lrs) - 1))

    def test_peak_reached_at_end_of_warmup(self):
        opt, sched = self._make(warmup=10, max_steps=100, lr=1.0)
        for _ in range(10):
            opt.step(); sched.step()
        # Right after warmup completes the factor is ~1.0 (full peak LR).
        assert opt.param_groups[0]["lr"] == pytest.approx(1.0, rel=1e-3)

    def test_decays_to_floor_at_max_steps(self):
        opt, sched = self._make(warmup=10, max_steps=100, min_lr_ratio=0.1, lr=1.0)
        for _ in range(100):
            opt.step(); sched.step()
        # At/after max_steps the LR sits at the floor, never below.
        assert opt.param_groups[0]["lr"] == pytest.approx(0.1, abs=1e-3)

    def test_never_below_floor_past_max_steps(self):
        opt, sched = self._make(warmup=10, max_steps=100, min_lr_ratio=0.1, lr=1.0)
        for _ in range(200):
            opt.step(); sched.step()
        assert opt.param_groups[0]["lr"] >= 0.1 - 1e-6


# ── Checkpoint round-trip ────────────────────────────────────────────────────


class TestCheckpoint:
    def _fresh(self):
        cfg = ModelConfig(
            n_layers=2, d_model=64, n_heads=4, n_kv_heads=2,
            d_ff=128, vocab_size=256, max_seq_len=64,
        )
        model = ALM(cfg)
        opt = build_optimizer(model, lr=3e-4, weight_decay=0.1)
        sched = build_scheduler(opt, warmup_steps=5, max_steps=50, min_lr_ratio=0.1)
        return model, opt, sched

    def test_save_and_load_restores_model_weights(self, tmp_path):
        model, opt, sched = self._fresh()
        # Take a couple of steps so weights differ from init.
        x = torch.randint(0, 256, (2, 16))
        for _ in range(3):
            loss = model(x).sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()

        path = tmp_path / "ckpt.pt"
        save_checkpoint(path, model=model, optimizer=opt, scheduler=sched,
                        step=3, config={"hello": "world"})

        model2, opt2, sched2 = self._fresh()
        ckpt = load_checkpoint(path, model=model2, optimizer=opt2, scheduler=sched2)

        assert ckpt["step"] == 3
        assert ckpt["config"] == {"hello": "world"}
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)

    def test_provenance_fields_present(self, tmp_path):
        model, opt, sched = self._fresh()
        path = tmp_path / "ckpt.pt"
        save_checkpoint(path, model=model, optimizer=opt, scheduler=sched,
                        step=0, config={})
        ckpt = torch.load(path, weights_only=False)
        # All fields required for resuming must be present.
        for key in ["model", "optimizer", "scheduler", "step", "rng",
                    "config", "git_commit", "dvc_data_hash"]:
            assert key in ckpt

    def test_optimizer_state_restored(self, tmp_path):
        model, opt, sched = self._fresh()
        x = torch.randint(0, 256, (2, 16))
        for _ in range(3):
            loss = model(x).sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        path = tmp_path / "ckpt.pt"
        save_checkpoint(path, model=model, optimizer=opt, scheduler=sched,
                        step=3, config={})

        model2, opt2, sched2 = self._fresh()
        load_checkpoint(path, model=model2, optimizer=opt2, scheduler=sched2)
        # AdamW exp_avg (momentum) buffers must survive the round-trip, else
        # resume would restart momentum from zero and perturb the trajectory.
        s1 = opt.state_dict()["state"]
        s2 = opt2.state_dict()["state"]
        assert s1.keys() == s2.keys()
        for k in s1:
            assert torch.equal(s1[k]["exp_avg"], s2[k]["exp_avg"])

    def test_resume_continues_deterministically(self, tmp_path):
        """A run split by a save/load must match one uninterrupted run.

        This is the core resumability guarantee: kill + resume == never killed.
        """
        def run(steps, resume_from=None, save_at=None):
            set_seed(42)
            model, opt, sched = self._fresh()
            start = 0
            if resume_from is not None:
                ck = load_checkpoint(resume_from, model=model, optimizer=opt,
                                     scheduler=sched)
                start = ck["step"]
            for s in range(start, steps):
                # Batch depends only on step index, so the resumed run sees the
                # exact same data at each step as the uninterrupted run.
                g = torch.Generator().manual_seed(s)
                x = torch.randint(0, 256, (2, 16), generator=g)
                loss = model(x).sum()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                if save_at is not None and s + 1 == save_at:
                    save_checkpoint(tmp_path / "mid.pt", model=model,
                                    optimizer=opt, scheduler=sched, step=s + 1,
                                    config={})
            return model

        # The per-step data stream is a pure function of the step index, so this
        # isolates optimizer/scheduler/param continuity (not dataloader RNG).
        full = run(10)
        run(5, save_at=5)  # writes mid.pt at step 5
        resumed = run(10, resume_from=tmp_path / "mid.pt")

        for p_full, p_res in zip(full.parameters(), resumed.parameters()):
            assert torch.allclose(p_full, p_res, atol=1e-6)
