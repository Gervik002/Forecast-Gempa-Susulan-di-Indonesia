"""Neural temporal point process baseline: GRU history encoder + log-normal mixture for the next
inter-event time ("intensity-free" TPP, Shchur et al. 2020; same family as RECAST).
Usage: python src/ntpp.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math

import numpy as np
import torch
import torch.nn as nn

from data import MC, PERIODS, ROOT, days, load_catalog

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


class LogNormMixTPP(nn.Module):
    def __init__(self, hidden=64, K=8):
        super().__init__()
        self.gru = nn.GRU(3, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 3 * K)
        self.K = K

    def forward(self, x):
        h, _ = self.gru(x)
        w, mu, ls = self.head(h).chunk(3, -1)
        return torch.log_softmax(w, -1), mu, ls.clamp(-5, 3)

    def logpdf(self, out, dt):
        lw, mu, ls = out
        ld = torch.log(dt.clamp(min=1e-6)).unsqueeze(-1)
        comp = lw - 0.5 * ((ld - mu) / torch.exp(ls)) ** 2 - ls - 0.5 * math.log(2 * math.pi)
        return torch.logsumexp(comp, -1) - ld.squeeze(-1)


def features(cat):
    dt = np.diff(cat.t, prepend=cat.t[0] - 0.5)
    zt = 2 * np.log1p(cat.z) / math.log(701.0) - 1
    x = np.c_[np.log(dt + 1e-5) / 5.0, (cat.m - MC) / 2.0, zt].astype(np.float32)
    return torch.as_tensor(x), torch.as_tensor(dt, dtype=torch.float32)


def score(model, x, dt, mask):
    """Full-sequence LL per event over masked targets: event i scored with history up to i-1."""
    with torch.no_grad():
        out = model(x[None].cuda())
        lp = model.logpdf(tuple(o[0, :-1] for o in out), dt[1:].cuda())
        m = torch.as_tensor(mask[1:], device="cuda")
        return float(lp[m].sum() / m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args()
    cat = load_catalog()
    x, dt = features(cat)
    masks = {k: ((cat.t >= days(PERIODS[k][0])) & (cat.t < days(PERIODS[k][1]))) for k in PERIODS}
    tr_idx = np.where(masks["train"])[0]
    L, burn = 320, 64
    res = []
    for seed in a.seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = LogNormMixTPP().cuda()
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        best, best_state = -1e9, None
        for it in range(a.iters):
            st = np.random.randint(max(tr_idx[0] - burn, 0), tr_idx[-1] - L, 64)
            idx = st[:, None] + np.arange(L)[None]
            xb, db = x[idx].cuda(), dt[idx].cuda()
            out = model(xb)
            lp = model.logpdf(tuple(o[:, :-1] for o in out), db[:, 1:])[:, burn:]
            loss = -lp.mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if it % 100 == 0:
                v = score(model, x, dt, masks["val"])
                if v > best:
                    best, best_state = v, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        r = {"kind": "ntpp_lognormmix", "spatial": False, "seed": seed, **{f"ll_{k}": score(model, x, dt, masks[k]) for k in PERIODS}}
        logger.info(json.dumps(r))
        res.append(r)
        torch.save(model.state_dict(), ROOT / "results" / "models" / f"ntpp_s{seed}.pt")
    (ROOT / "results" / "ntpp.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
