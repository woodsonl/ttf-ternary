"""Layer-streamed scores of a converted Ling-3.0 run (ttfconv.bailing.convert's OUT) on token rows: the same rows,
batching and head arithmetic as ttfconv.bailing.score, which scores the float model, so the two compare directly.

Rows with "answer" (MMLU 5-shot): the pick is the argmax of the four choice tokens' logits at the last prompt position.
Other rows (WikiText-2, held-out windows): mean next-token loss and perplexity, the softmax over the first --vocab
logits. One converted layer (ttf.bailing.student) is on the device at a time; the residual stream of every row stays in
host memory and is saved every --save layers to OUT.stream (resume), which is deleted when OUT is written.
  python -m ttf.bailing.score HF_DIR RUN_DIR IDS.safetensors OUT.json [--act-bits 8] [--vocab 157153] [--tokens 16384]
"""
import argparse, gc, json, math, os, time
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ttf.bailing.eval import Run
from ttf.bailing.student import offload, run


def normed(R, x):
    """the final norm on residual rows x [n, d], the rotation undone (Run.logits' arithmetic before the head)"""
    g = R.rd.get("model.norm.weight").float().to(R.dev)
    x = x.float().to(R.dev)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + R.cfg.rms_norm_eps)
    if R.Q is not None:
        x = x @ R.Q.to(R.dev)
    return x * g


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hf"); ap.add_argument("run"); ap.add_argument("ids"); ap.add_argument("out")
    ap.add_argument("--act-bits", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=0, help="softmax over the first VOCAB logits (0: all)")
    ap.add_argument("--tokens", type=int, default=16384, help="padded tokens per batch")
    ap.add_argument("--save", type=int, default=6, help="save the stream every SAVE layers")
    ap.add_argument("--layers", type=int, default=0, help="the first LAYERS layers only (a smoke test)")
    ap.add_argument("--rows", type=int, default=0, help="the first ROWS rows only (a smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, flush=True)
    if not a.device.startswith("cuda"):     # fla's kernels need a GPU: the torch reference paths on the CPU
        from transformers.models.bailing_hybrid import modeling_bailing_hybrid  # noqa: F401
        from ttfconv.arch import cpu_reference_kernels
        cpu_reference_kernels()
    R = Run(a.hf, a.run, a.device)
    nl = a.layers or R.cfg.num_hidden_layers
    t = load_file(a.ids)
    ids = t["ids"]
    lens = t["len"] if "len" in t else torch.full((ids.shape[0],), ids.shape[1])
    keep = torch.arange(a.rows) if a.rows else torch.arange(ids.shape[0])
    batches, cur = [], []      # rows by length, as many per batch as fit --tokens padded
    for r in keep[torch.argsort(lens[keep])].tolist():
        if cur and (len(cur) + 1) * int(lens[r]) > a.tokens:
            batches.append(cur); cur = []
        cur.append(r)
    batches.append(cur)
    batches = [(torch.tensor(b), int(lens[b].max())) for b in batches]
    sp = a.out + ".stream"
    if os.path.exists(sp):
        st = torch.load(sp, weights_only=True); first, hs = st["layer"], st["h"]
    else:
        first, hs = 0, [R.embed(ids[b, :n]) for b, n in batches]
    log(f"{len(keep)} rows, {int(lens[keep].sum())} tokens, {len(batches)} batches; start at layer {first}; "
        f"act bits {a.act_bits}")
    for li in range(first, nl):
        t0 = time.time()
        m = R.layer(li, a.act_bits).to(a.device)
        for h in hs:
            h.copy_(run(m, h.to(a.device)).to("cpu", h.dtype))
        offload(m)
        del m
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
        if (li + 1) % a.save == 0 and li + 1 < nl:
            torch.save({"layer": li + 1, "h": hs}, sp + ".tmp"); os.replace(sp + ".tmp", sp)
        log(f"layer {li}: {time.time() - t0:.0f}s")
    res = {"model": a.hf, "run": a.run, "ids": a.ids, "act_bits": a.act_bits, "layers": nl}
    H = R.rd.get("lm_head.weight").float().to(a.device)
    if "answer" in t:
        C = H[t["choice_ids"].to(a.device)]
        pick = torch.full((ids.shape[0],), -1, dtype=torch.long)
        conf = torch.zeros(ids.shape[0])
        for (b, _), h in zip(batches, hs):
            z = normed(R, h[torch.arange(len(b)), lens[b] - 1]) @ C.T
            pick[b] = z.argmax(-1).cpu()
            conf[b] = z.softmax(-1).cpu()[torch.arange(len(b)), t["answer"][b]]
        ok = pick[keep] == t["answer"][keep]
        res.update(correct=int(ok.sum()), total=len(ok), accuracy=float(ok.float().mean()),
                   mean_correct_prob=float(conf[keep].mean()), picks=pick[keep].tolist())
    else:
        V = a.vocab or H.shape[0]
        nll, cnt = 0.0, 0
        for (b, n), h in zip(batches, hs):
            for i, r in enumerate(b.tolist()):
                z = normed(R, h[i, :int(lens[r]) - 1]) @ H[:V].T
                nll += float(F.cross_entropy(z, ids[r, 1:int(lens[r])].to(a.device), reduction="sum"))
                cnt += int(lens[r]) - 1
        res.update(loss=nll / cnt, perplexity=math.exp(nll / cnt), tokens=cnt)
    json.dump(res, open(a.out, "w"))
    if os.path.exists(sp):
        os.remove(sp)
    log({k: v for k, v in res.items() if k != "picks"})


if __name__ == "__main__":
    main()
