"""Stage 1: fit the arterial NCA of one case to its biplane DSA.

The NCA lives on the artery compartment, is seeded at the carotid root, and runs K steps per 0.5 s of real time; DSA frame j of view v
is compared with the state at that view's step for frame j. Image = 1 - exp(-k_v * ray sum of attenuation) (k_v fitted per view).
Loss: weighted squared error against the baseline-subtracted DSA on frames 1..J (artery-mask pixels 50, vein-only pixels 0, other
pixels the domain projects to 0.05) + lam * mean attenuation. Adam, 1500 iterations; if the model collapses to the seed (mean
attenuation < 0.02 at iteration 100) or hits NaN, training restarts at the next learning rate.

Outputs in --out: <pid>_artery.pt (weights + log_k), <pid>_artery.json, <pid>_artery_pred.npz (attenuation at every saved step).
Usage: python -m nca_vessel.train_artery case.json --out outputs/<pid> [--wandb_project nca-vessel]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from .case import BG_W, FRAME_S, VESSEL_W, Case, common_npz, frame_steps, setup
from .model import GATE_THR, ArteryNCA


def loss_weights(S, dev):
    return [torch.where(S["art"][v], torch.as_tensor(VESSEL_W, device=dev),
                        torch.where(S["vpx"][v], torch.zeros((), device=dev), torch.as_tensor(BG_W, device=dev))) * S["reach"][v] for v in (0, 1)]


def schedule(S, K):
    """-> per-view frame times, per-view steps, union of saved steps, per-view index of frames 1..J in the saved states."""
    tv, sv = frame_steps(S["views"], S["J"], K)
    union = sorted(set(int(s) for v in (0, 1) for s in sv[v][1:]))
    pos = {s: i for i, s in enumerate(union)}
    idx = [[pos[int(s)] for s in sv[v][1:]] for v in (0, 1)]
    return tv, sv, union, idx


def render_loss(S, att, log_k, w, idx):
    J = S["J"]
    pred = [torch.stack([S["proj"].render(att[i] * torch.exp(log_k[v]), v, "noisy_or") for i in idx[v]]) for v in (0, 1)]
    per = [(((pred[v] - S["tgt"][v][1:J + 1]) ** 2) * w[v]).mean(dim=(1, 2)) for v in (0, 1)]
    return sum(per[v].mean() for v in (0, 1)) / 2, pred


def rollout(model, S, union, train, use_ckpt=True):
    return model.rollout(S["static"], S["seed"], S["tabs"], S["ops"], union[-1], set(union), train=train, use_ckpt=use_ckpt)


def train(S, w, lr, union, idx, iters, lam, log):
    torch.manual_seed(0)
    dev = S["static"].device
    model = ArteryNCA().to(dev)
    log_k = torch.nn.Parameter(torch.full((2,), float(np.log(0.3)), device=dev))
    opt = torch.optim.Adam(list(model.parameters()) + [log_k], lr=lr)
    t0, hist = time.time(), []
    for it in range(1, iters + 1):
        opt.zero_grad()
        att = rollout(model, S, union, True)
        tr, _ = render_loss(S, att, log_k, w, idx)
        loss = tr + lam * torch.stack([x.mean() for x in att]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        log(dict(it=it, train_loss_batch=float(tr), total_loss=float(loss), lr=lr))
        if it % 50 == 0 or it == 1:
            with torch.no_grad():
                att_e = rollout(model, S, union, False, False)
                tr_e, _ = render_loss(S, att_e, log_k, w, idx)
            ma = float(torch.stack(att_e).mean())
            hist.append((it, float(tr_e), ma))
            log(dict(eval_train_loss=float(tr_e), mean_att=ma, frac_active_any=float((torch.stack(att_e) >= GATE_THR).any(0).float().mean())))
            print(f"lr {lr} it {it:5d} ({(time.time() - t0) / it:.2f} s/it) train {float(tr_e):.5f} mean att {ma:.4f} "
                  f"k {torch.exp(log_k).tolist()}", flush=True)
            if not np.isfinite(float(tr_e)) or (it == 100 and ma < 0.02):
                return None, f"{'NaN' if not np.isfinite(float(tr_e)) else 'collapse'} at it {it} (mean att {ma:.4f})"
    with torch.no_grad():
        att_e = rollout(model, S, union, False, False)
        tr_e, pred = render_loss(S, att_e, log_k, w, idx)
    if not np.isfinite(float(tr_e)):
        return None, "NaN at the end"
    return dict(model=model, log_k=log_k, att=att_e, train_loss=float(tr_e), hist=hist), None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--lam", type=float, default=0.01)
    ap.add_argument("--lrs", type=float, nargs="+", default=[2e-3, 1e-3, 5e-4])
    ap.add_argument("--wandb_project", default=None, help="log to Weights & Biases under this project (optional)")
    a = ap.parse_args(argv)
    case = Case(a.case)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = setup(case, "artery", a.K, dev)
    tv, sv, union, idx = schedule(S, a.K)
    w = loss_weights(S, dev)
    print(f"{case.pid}: {S['n']} artery voxels, {S['n_seed']} seed voxels, J={S['J']}, onsets {[v['onset'] for v in S['views']]}, "
          f"steps a {sv[0].tolist()} b {sv[1].tolist()}", flush=True)
    res, tried = None, []
    for lr in a.lrs:
        run = None
        if a.wandb_project:
            import wandb
            run = wandb.init(project=a.wandb_project, name=f"{case.pid}_artery_lr{lr:g}", reinit=True,
                             config=dict(vars(a), lr=lr, pid=case.pid, n_voxels=S["n"], J=S["J"], total_steps=union[-1],
                                         slurm_job_id=os.environ.get("SLURM_JOB_ID")))
        res, why = train(S, w, lr, union, idx, a.iters, a.lam, (run.log if run else (lambda d: None)))
        tried.append(dict(lr=lr, failed=why))
        if run:
            run.summary.update(dict(train_loss=res["train_loss"] if res else None, failed=why))
            run.finish(exit_code=0 if res else 1)
        if res is not None:
            res["lr"] = lr
            break
        print(f"lr {lr}: {why}; next lr", flush=True)
    assert res is not None, f"all learning rates failed: {tried}"
    att = np.stack([x.cpu().numpy() for x in res["att"]]).astype(np.float16)
    np.savez_compressed(out / f"{case.pid}_artery_pred.npz", att_steps=att, step=np.array(union), time_s=np.array(union) * FRAME_S / a.K,
                        idx_a=np.array(idx[0]), idx_b=np.array(idx[1]), tv_a=tv[0], tv_b=tv[1], **common_npz(S))
    torch.save(dict(model=res["model"].state_dict(), log_k=res["log_k"].detach().cpu()), out / f"{case.pid}_artery.pt")
    (out / f"{case.pid}_artery.json").write_text(json.dumps(dict(
        pid=case.pid, K=a.K, J=S["J"], lam=a.lam, lr=res["lr"], lrs_tried=tried, n_voxels=S["n"], train_loss=res["train_loss"],
        history=res["hist"], tv=[t.tolist() for t in tv], steps=[s.tolist() for s in sv], total_steps=union[-1]), indent=1))
    print(f"saved; train loss {res['train_loss']:.5f} at lr {res['lr']}", flush=True)


if __name__ == "__main__":
    main()
