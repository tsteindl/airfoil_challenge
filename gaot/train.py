"""Training loop for the GAOT surrogate.

Checkpoints carry the loss/score history and the normalisation statistics as well as the
weights, so the notebook can redraw every plot and export a submission without ever
re-running training.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from gaot.data import AirfoilData
from gaot.evaluate import evaluate, format_eval
from gaot.losses import metric_loss, warmup_mse
from gaot.model import GAOT


@dataclass
class Config:
    dim: int = 256
    n_blocks: int = 8
    n_heads: int = 8
    n_eta: int = 24
    n_s: int = 96
    patch: int = 2
    code_dropout: float = 0.25

    steps: int = 6000
    batch_size: int = 8
    n_points: int = 8192
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    mse_warmup_steps: int = 300
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    mirror_p: float = 0.5
    # Mach and Cp carry essentially the whole score; P and T follow analytically from
    # them, so they are down-weighted rather than dropped.
    field_weights: tuple = (1.0, 1.0, 0.3, 0.3)

    eval_every: int = 500
    eval_max_cases: int = 120
    seed: int = 0
    tag: str = "gaot"


@dataclass
class History:
    step: list = field(default_factory=list)
    loss: list = field(default_factory=list)
    rel: list = field(default_factory=list)  # per-field, on the training batch
    eval_step: list = field(default_factory=list)
    eval_score: list = field(default_factory=list)
    eval_rel: list = field(default_factory=list)
    lr: list = field(default_factory=list)


def lr_at(step: int, cfg: Config) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(cfg.steps - cfg.warmup_steps, 1)
    return cfg.lr * 0.5 * (1 + np.cos(np.pi * min(t, 1.0))) + 1e-6


def train(
    cfg: Config,
    data: AirfoilData | None = None,
    cache_dir: str = "cache",
    ckpt_dir: str = "checkpoints",
    device: str = "cuda",
    log_every: int = 50,
    verbose: bool = True,
):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if data is None:
        data = AirfoilData(cache_dir, device=device, seed=cfg.seed)
    if verbose:
        print(data.summary())

    model = GAOT(
        dim=cfg.dim, n_blocks=cfg.n_blocks, n_heads=cfg.n_heads, n_eta=cfg.n_eta,
        n_s=cfg.n_s, patch=cfg.patch, code_dropout=cfg.code_dropout,
    ).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_par = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"{cfg.tag}: {n_par / 1e6:.2f}M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    weights = torch.tensor(cfg.field_weights, device=device)
    hist, best = History(), {"score": -1e9}
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)

        b = data.sample_train(cfg.batch_size, cfg.n_points, rng, cfg.mirror_p)
        with torch.autocast("cuda", torch.bfloat16, enabled=device == "cuda"):
            pred = model(b["coords"], b["bf"], b["case"], b["code"], b["surf"])
        pred, true = pred.float(), b["fields"]

        loss, rel = metric_loss(pred, true, weights)
        if step < cfg.mse_warmup_steps:
            loss = warmup_mse(pred, true)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        with torch.no_grad():  # EMA; ramps in so the early, fast-moving phase is not frozen in
            d = min(cfg.ema_decay, (step + 1) / (step + 10))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm.detach(), 1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        if step % log_every == 0 or step == cfg.steps - 1:
            hist.step.append(step)
            hist.loss.append(float(loss))
            hist.rel.append([float(x) for x in rel])
            hist.lr.append(lr_at(step, cfg))
            if verbose and step % (log_every * 4) == 0:
                print(
                    f"  step {step:5d}  loss {float(loss):.4f}  "
                    f"relL2 M={rel[0]:.3f} Cp={rel[1]:.3f}  {time.time() - t0:.0f}s",
                    flush=True,
                )

        last = step == cfg.steps - 1
        if (step + 1) % cfg.eval_every == 0 or last:
            res = evaluate(ema, data, "val", max_cases=None if last else cfg.eval_max_cases)
            hist.eval_step.append(step)
            hist.eval_score.append(res["score"])
            hist.eval_rel.append(res["per_field"])
            if verbose:
                print(f"  [eval @ {step + 1}] {format_eval(res)}", flush=True)
            if res["score"] > best["score"]:
                best = {"score": res["score"], "step": step, "eval": res}
                save_checkpoint(ckpt_path / f"{cfg.tag}_best.pt", ema, cfg, data, hist, best)

    save_checkpoint(ckpt_path / f"{cfg.tag}_last.pt", ema, cfg, data, hist, best)
    if verbose:
        print(f"done in {(time.time() - t0) / 60:.1f} min; best val score {best['score']:.4f}")
    return {"model": ema, "history": hist, "best": best, "data": data, "config": cfg}


def save_checkpoint(path, model, cfg, data, hist, best) -> None:
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": asdict(cfg),
            "stats": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in data.stats.items()},
            "history": asdict(hist),
            "best": best,
        },
        path,
    )


def load_checkpoint(path, device="cuda"):
    """Rebuild the model and its history from disk - no training required."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ck["config"])
    model = GAOT(
        dim=cfg.dim, n_blocks=cfg.n_blocks, n_heads=cfg.n_heads, n_eta=cfg.n_eta,
        n_s=cfg.n_s, patch=cfg.patch, code_dropout=cfg.code_dropout,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"model": model, "config": cfg, "stats": ck["stats"],
            "history": ck["history"], "best": ck["best"]}


def append_results(row: dict, path: str = "RESULTS.md") -> None:
    """Append one run to the results log."""
    p = Path(path)
    cols = ["tag", "steps", "params_M", "val_score", "Mach", "CoefPressure",
            "Pressure", "Temperature", "minutes", "notes"]
    if not p.exists():
        p.write_text(
            "# GAOT run log\n\n"
            "Val split is **by airfoil** (unseen geometries), scored on every cell.\n\n"
            "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
        )
    p.write_text(p.read_text() + "| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=Config.steps)
    ap.add_argument("--tag", default=Config.tag)
    ap.add_argument("--batch-size", type=int, default=Config.batch_size)
    ap.add_argument("--n-points", type=int, default=Config.n_points)
    ap.add_argument("--lr", type=float, default=Config.lr)
    ap.add_argument("--dim", type=int, default=Config.dim)
    ap.add_argument("--n-blocks", type=int, default=Config.n_blocks)
    args = ap.parse_args()
    cfg = Config(steps=args.steps, tag=args.tag, batch_size=args.batch_size,
                 n_points=args.n_points, lr=args.lr, dim=args.dim, n_blocks=args.n_blocks)
    out = train(cfg)
    r = out["best"]["eval"]["per_field"]
    append_results({
        "tag": cfg.tag, "steps": cfg.steps,
        "params_M": round(sum(p.numel() for p in out["model"].parameters()) / 1e6, 2),
        "val_score": round(out["best"]["score"], 4),
        **{k: round(v, 4) for k, v in r.items()},
        "notes": json.dumps({"lr": cfg.lr, "bs": cfg.batch_size, "np": cfg.n_points}),
    })
