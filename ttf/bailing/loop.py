"""A recurrent-depth loop adapter over a converted Ling-3.0 run (ttfconv.bailing.convert's OUT), after the R5-A
adapter of jasontitus/dsv41-loop-eval on DeepSeek-V4.1-Flash: trained on the float model or on the ternary one, and
scored by held-out loss on either.

The layers before the core run once, the core layers a..b (--core, default the 60%-90% band of the stack, as R5-A's
24-35 of 40) run twice, the coda layers after b run once. Pass 2 reads pass 1's output h1 with a rank --rank float
adapter A B^T (A at 0) on every linear of the core layers but the routed experts' (the router is no linear), on in pass
2 only, and enters the stream through a per-channel gate g at 0: h = h1 + g * (core'(h1) - h1). The coda layers carry
adapters of their own. At g = 0 with the adapters at 0 the model is the stock one. Each pass runs the whole window
with no cache, so pass 2 keeps no state of pass 1's (R5-A's per-pass caches).

Training: next-token loss on random DATA windows (the conversion's held-out tail kept out), AdamW on g and the
adapters. The frozen layers stream to the device one at a time; the coda and core layers' inputs are kept on the host
and the layers run again with grad on the way back (the gradient stops at h1, which no parameter feeds).
LoopCD (arXiv 2610.02185, logit space, reference = the previous pass): logits z2 + w (z2 - z1), z1 the head on the
coda's output from h1.
  python -m ttf.bailing.loop HF_DIR CONV DATA.bin OUT [--base ternary|float] [--steps 200] [--batch 8] [--rank 16]
      [--core 14-21] [--eval-bases float,ternary] [--omega 0,0.3] [--load OUT/loop.pt]
Output: OUT/loop.pt (g and the adapters), OUT/loop.json (the training curve; per eval base the stock held-out loss
and the looped one at each LoopCD weight).
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ttf.bailing.eval import Run
from ttf.bailing.student import Adapted, Lora, Plus, _set, offload, run, teacher
from ttf.q38.moe import TernLinear
from ttf.q38.train import lr_at
from ttfconv.bailing import convert as C


def _dims(m):
    if isinstance(m, nn.Linear):
        return m.in_features, m.out_features
    if isinstance(m, Plus):
        return _dims(m.m)
    if isinstance(m, Adapted):
        return _dims(m.t)
    return m.K, m.N


class Lo(nn.Module):
    """a frozen linear and a float adapter A B^T on its input (A at 0), added while .on"""
    def __init__(self, m, r):
        super().__init__()
        K, N = _dims(m)
        self.m, self.lora, self.on = m, Lora(1, K, N, r), False

    def forward(self, x):
        y = self.m(x)
        return y + self.lora(x).to(y.dtype) if self.on else y


def wrap(m, r):
    """an adapter on every linear of the layer shell m but the routed experts'; {path: Lo}"""
    L, out = m.layers[0], {}
    for name, mod in list(L.named_modules()):
        if "experts" in name.split(".") or any(name.startswith(p + ".") for p in out):
            continue
        if isinstance(mod, (nn.Linear, TernLinear, Plus, Adapted)):
            out[name] = Lo(mod, r)
    for name, lo in out.items():
        _set(L, name, lo)
    return out


def layers(R, base, act_bits=0):
    """the run's layer shells on the host: the Hub's float layers folded as the conversion folded them, or the
    converted ternary layers"""
    n = R.cfg.num_hidden_layers
    if base == "float":
        rules = None if R.Q is None else C.fold_rules(R.cfg)
        return [teacher(R.rd, R.cfg, i, rules, R.Q, "cpu", R.dt) for i in range(n)]
    return [R.layer(i, act_bits) for i in range(n)]


def default_core(n):
    return round(0.6 * n), n - 1 - max(1, round(0.1 * n))


class Loop:
    """g and the core (pass 2) and coda adapters over a list of layer shells"""
    def __init__(self, Ls, core, r, d):
        a, b = core
        self.Ls, self.pre, self.core, self.coda = Ls, range(a), range(a, b + 1), range(b + 1, len(Ls))
        self.g = nn.Parameter(torch.zeros(d))
        self.lo = {i: wrap(Ls[i], r) for i in (*self.core, *self.coda)}

    def params(self):
        return [self.g] + [p for i in self.lo for lo in self.lo[i].values() for p in lo.lora.parameters()]

    def set(self, idx, on):
        for i in idx:
            for lo in self.lo[i].values():
                lo.on = on

    def state(self):
        sd = {"g": self.g.detach().cpu().clone()}
        for i in self.lo:
            for n, lo in self.lo[i].items():
                sd[f"L{i}.{n}.A"], sd[f"L{i}.{n}.B"] = lo.lora.A.detach().cpu().clone(), lo.lora.B.detach().cpu().clone()
        return sd

    @torch.no_grad()
    def load(self, sd):
        self.g.copy_(sd["g"])
        for i in self.lo:
            for n, lo in self.lo[i].items():
                lo.lora.A.copy_(sd[f"L{i}.{n}.A"]); lo.lora.B.copy_(sd[f"L{i}.{n}.B"])


@torch.no_grad()
def fwd(L, h, dev, mb):
    """h [n, T, d] (host) through one layer shell -> a new host tensor"""
    L.to(dev)
    out = torch.empty_like(h)
    for b0 in range(0, h.shape[0], mb):
        out[b0:b0 + mb] = run(L, h[b0:b0 + mb].to(dev)).to("cpu", h.dtype)
    offload(L)
    return out


def back(L, x, gy, dev, mb):
    """the layer run again on its input x with grad; gy (the gradient at its output) goes back to its adapters and
    the returned gradient at its input (fp32, host)"""
    L.to(dev)
    gx = torch.empty(x.shape)
    for b0 in range(0, x.shape[0], mb):
        xi = x[b0:b0 + mb].to(dev).requires_grad_(True)
        y = run(L, xi)
        y.backward(gy[b0:b0 + mb].to(dev, y.dtype))
        gx[b0:b0 + mb] = xi.grad.to("cpu", torch.float32)
    offload(L)
    return gx


def head(R, h, ids, dev, mb, grad=False, ref=None, w=0.0):
    """mean next-token loss of streams h [n, T, d] with convert.eval_loss's head (LoopCD against ref with weight w);
    grad: also the gradient of that mean at h (fp32, host)"""
    n, tot = h.shape[0] * (h.shape[1] - 1), 0.0
    gh = torch.empty(h.shape) if grad else None
    for b0 in range(0, h.shape[0], mb):
        x = h[b0:b0 + mb].to(dev).float().requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            z = R.logits(x)
            if ref is not None and w:
                z = z + w * (z - R.logits(ref[b0:b0 + mb]))
            y = ids[b0:b0 + mb].to(dev)
            l = F.cross_entropy(z[:, :-1].reshape(-1, z.shape[-1]), y[:, 1:].reshape(-1), reduction="sum")
        if grad:
            (l / n).backward()
            gh[b0:b0 + mb] = x.grad.cpu()
        tot += float(l.detach())
    return tot / n, gh


def _blend(h1, y, g):
    return (h1.float() + g.detach().cpu() * (y.float() - h1.float())).to(h1.dtype)


def step(R, lp, ids, dev, mb):
    """one training pass on windows ids [B, T]: the gradients of the mean next-token loss land on lp's parameters
    (added to what is there); returns the loss"""
    h = R.embed(ids)
    for i in lp.pre:
        h = fwd(lp.Ls[i], h, dev, mb)
    lp.set(lp.core, False)
    for i in lp.core:
        h = fwd(lp.Ls[i], h, dev, mb)
    h1, xs = h, {}
    lp.set(lp.core, True); lp.set(lp.coda, True)
    for i in lp.core:
        xs[i] = h
        h = fwd(lp.Ls[i], h, dev, mb)
    y = h
    h = _blend(h1, y, lp.g)
    for i in lp.coda:
        xs[i] = h
        h = fwd(lp.Ls[i], h, dev, mb)
    loss, gh = head(R, h, ids, dev, mb, grad=True)
    for i in reversed(lp.coda):
        gh = back(lp.Ls[i], xs[i], gh, dev, mb)
    gg = (gh * (y.float() - h1.float())).sum((0, 1))
    lp.g.grad = gg if lp.g.grad is None else lp.g.grad + gg
    if bool(lp.g.detach().any()):                 # (at g = 0 no gradient reaches pass 2)
        gh = gh * lp.g.detach()
        for i in reversed(lp.core):
            gh = back(lp.Ls[i], xs[i], gh, dev, mb)
    return loss


@torch.no_grad()
def evaluate(R, lp, ids, dev, mb, omegas):
    """held-out loss: stock (one pass, the coda's adapters off) and looped at each LoopCD weight"""
    h = R.embed(ids)
    for i in lp.pre:
        h = fwd(lp.Ls[i], h, dev, mb)
    lp.set(lp.core, False); lp.set(lp.coda, False)
    for i in lp.core:
        h = fwd(lp.Ls[i], h, dev, mb)
    h1 = s = h
    for i in lp.coda:
        s = fwd(lp.Ls[i], s, dev, mb)
    out = {"stock": head(R, s, ids, dev, mb)[0]}
    lp.set(lp.core, True); lp.set(lp.coda, True)
    y = h1
    for i in lp.core:
        y = fwd(lp.Ls[i], y, dev, mb)
    z1, z2 = h1, _blend(h1, y, lp.g)
    for i in lp.coda:
        z1, z2 = fwd(lp.Ls[i], z1, dev, mb), fwd(lp.Ls[i], z2, dev, mb)
    for w in omegas:
        out[f"loop_w{w:g}"] = head(R, z2, ids, dev, mb, ref=z1, w=w)[0]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hf"); ap.add_argument("conv"); ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--base", default="ternary", choices=["ternary", "float"], help="the model the adapter trains on")
    ap.add_argument("--eval-bases", default="float,ternary")
    ap.add_argument("--core", default="", help="a-b, the looped layers (default: the 60%%-90%% band)")
    ap.add_argument("--steps", type=int, default=200); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=0, help="training window (0: the conversion's)")
    ap.add_argument("--mb", type=int, default=2); ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--omega", default="0,0.3", help="LoopCD weights to score")
    ap.add_argument("--act-bits", type=int, default=0)
    ap.add_argument("--load", help="a trained loop.pt to score (no training)")
    ap.add_argument("--hold", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    os.makedirs(a.out, exist_ok=True)
    R = Run(a.hf, a.conv, a.device)
    n, d, dev = R.cfg.num_hidden_layers, R.cfg.hidden_size, a.device
    core = tuple(map(int, a.core.split("-"))) if a.core else default_core(n)
    omegas = [float(w) for w in a.omega.split(",")]
    res = {"core": list(core), "rank": a.rank, "base": a.base, "steps": 0 if a.load else a.steps, "curve": [],
           "eval": {}}
    sd = torch.load(a.load, map_location="cpu", weights_only=True) if a.load else None
    if sd is None and a.steps:
        lp = Loop(layers(R, a.base, a.act_bits), core, a.rank, d)
        opt = torch.optim.AdamW(lp.params(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
        log(f"{n} layers, core {core[0]}-{core[1]}, {sum(p.numel() for p in lp.params()) / 1e6:.2f} M loop "
            f"parameters (rank {a.rank}), trained on the {a.base} model, {dev} {R.dt}")
        data = np.memmap(a.data, dtype=np.uint32, mode="r")
        seq = a.seq or R.meta["seq"]
        hi = len(data) - max(a.hold, R.meta["eval_windows"] * R.meta["seq"]) - seq - 1   # (no window reaches the tail)
        rng = np.random.default_rng(a.seed)
        for s in range(a.steps):
            t0, lr = time.time(), lr_at(s, a.steps, a.lr, a.min_lr, a.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            ids = torch.from_numpy(np.stack([data[o:o + seq].astype(np.int64) for o in rng.integers(0, hi, a.batch)]))
            loss = step(R, lp, ids, dev, a.mb)
            opt.step(); opt.zero_grad(set_to_none=True)
            res["curve"].append({"step": s + 1, "loss": loss, "g": float(lp.g.detach().abs().mean()), "lr": lr})
            log(f"step {s + 1}: loss {loss:.4f}, |g| {res['curve'][-1]['g']:.4f}, lr {lr:.2e}, {time.time() - t0:.1f}s")
        sd = lp.state()
        torch.save(sd, os.path.join(a.out, "loop.pt"))
        del lp, opt
    ids_e = R.held_out(a.data)
    for eb in a.eval_bases.split(","):
        lp = Loop(layers(R, eb, a.act_bits), core, a.rank, d)
        if sd is not None:
            lp.load(sd)
        res["eval"][eb] = evaluate(R, lp, ids_e, dev, a.mb, omegas)
        log(f"{eb}: {json.dumps(res['eval'][eb])}")
        del lp
    json.dump(res, open(os.path.join(a.out, "loop.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
