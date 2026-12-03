"""Greedy generation from a converted Ling-3.0 run (ttfconv.bailing.convert's OUT), layer-major with a cache, and
HumanEval sampling with ExLlamaV3's eval/humaneval.py protocol.

Each prompt is prefilled alone (no padding: the delta attention's recurrent state and the centred ternary layers
would carry pad rows), one decoder layer on the device at a time; the per-prompt caches of a layer are then merged
into one batch (the delta attention's conv and recurrent states stacked, the latent attention's cache right-padded
and masked), and decoding runs every live sequence one token per step, each layer loaded once per step.

HumanEval (ExLlamaV3's protocol): raw completion of each problem's prompt with no BOS, greedy, at most --max-tokens
new tokens and at least 6, token healing (the prompt's last token removed and the first new token constrained to
start with its text), a sample ending at EOS, at "```", or at a line that starts unindented; the sample's completion
is four spaces plus the stripped text. Score the output jsonl with human-eval's checker.
  python -m ttf.bailing.humaneval HF_DIR OUT samples.jsonl --problems HumanEval.jsonl.gz [--act-bits 8]
      [--max-tokens 768] [--limit N]
  python -m ttf.bailing.humaneval HF_DIR OUT --prompt-file P.txt --new 24     (ttf.bailing.eval --prompt's output)
"""
import argparse, gzip, json, sys, time
import torch
import torch.nn.functional as F
from transformers import DynamicCache

from ttf.bailing.eval import Run
from ttf.bailing.student import offload


def _tensors(c, fn):
    """fn applied to every tensor a cache's layers hold (a tensor attribute, or the values of a dict attribute)"""
    for lay in c.layers:
        for k, v in vars(lay).items():
            if torch.is_tensor(v):
                setattr(lay, k, fn(k, v))
            elif isinstance(v, dict) and any(torch.is_tensor(t) for t in v.values()):
                setattr(lay, k, {i: fn(k, t) if torch.is_tensor(t) else t for i, t in v.items()})


def cache_to(c, dev):
    _tensors(c, lambda k, t: t.to(dev))
    for lay in c.layers:
        if hasattr(lay, "device"):
            lay.device = torch.device(dev)
    return c


def cache_select(c, idx):
    _tensors(c, lambda k, t: t.index_select(0, idx.to(t.device)))


def _cat(k, ts, L):
    if k in ("keys", "values"):
        ts = [F.pad(t, (0, 0, 0, L - t.shape[-2])) for t in ts]
    return torch.cat(ts, 0)


def cache_merge(cs, lens):
    """one batch cache from single-sequence caches; attention keys and values right-padded to the longest prompt"""
    L, out = max(lens), cs[0]
    lay = out.layers[0]
    for k, v0 in list(vars(lay).items()):
        vals = [getattr(c.layers[0], k) for c in cs]
        if torch.is_tensor(v0):
            setattr(lay, k, _cat(k, vals, L))
        elif isinstance(v0, dict) and any(torch.is_tensor(t) for t in v0.values()):
            setattr(lay, k, {i: _cat(k, [v[i] for v in vals], L) if torch.is_tensor(t) else t for i, t in v0.items()})
    return out


class Gen:
    def __init__(self, R, act_bits, dev, log=print):
        self.R, self.dev, self.log = R, dev, log
        n = R.cfg.num_hidden_layers
        self.layers = [R.layer(i, act_bits) for i in range(n)]
        self.full = [R.cfg.layer_types[i] == "full_attention" for i in range(n)]

    def _call(self, i, x, cache, pos, mask):
        if not self.full[i]:        # the delta attention takes no mask, and its cache has no length to build one
            kw = dict(attention_mask={"full_attention": None, "linear_attention": None})
        else:
            kw = dict(attention_mask=mask.to(self.dev)) if mask is not None else {}
        return self.layers[i](inputs_embeds=x.to(self.dev), past_key_values=cache, use_cache=True,
                              position_ids=pos.to(self.dev), **kw).last_hidden_state

    @torch.no_grad()
    def prefill(self, prompts):
        """prompts: lists of token ids; returns (last hidden rows [B, d] on the host, per-layer batch caches)"""
        hs = [self.R.embed(torch.tensor([p])) for p in prompts]
        lens, caches = [len(p) for p in prompts], []
        for i, m in enumerate(self.layers):
            t0 = time.time()
            m.to(self.dev)
            cs = []
            for b in range(len(prompts)):
                c = DynamicCache(config=m.config)
                hs[b] = self._call(i, hs[b], c, torch.arange(lens[b])[None], None).to("cpu")
                cs.append(cache_to(c, "cpu"))
            offload(m)
            caches.append(cache_merge(cs, lens))
            self.log(f"prefill layer {i}: {time.time() - t0:.1f}s")
        return torch.cat([h[:, -1] for h in hs]), caches

    @torch.no_grad()
    def step(self, ids, caches, pos, mask):
        """one token for each live sequence: ids [B], pos [B] (its position), mask [B, past + 1] -> last hidden [B, d]"""
        h = self.R.embed(ids[:, None])
        for i, m in enumerate(self.layers):
            m.to(self.dev); cache_to(caches[i], self.dev)
            h = self._call(i, h, caches[i], pos[:, None], mask).to("cpu")
            offload(m); cache_to(caches[i], "cpu")
        return h[:, -1]

    @torch.no_grad()
    def logits(self, h):
        return self.R.logits(h).float()


def decode(G, prompts, steps, choose):
    """greedy decoding of a batch: choose(t, logits [live, vocab] on the host, live) -> (next ids [live], rows that
    go on); a sequence leaves the batch when its row is not returned"""
    h, caches = G.prefill(prompts)
    live = list(range(len(prompts)))
    lens = torch.tensor([len(p) for p in prompts])
    pos, mask = lens.clone(), (torch.arange(int(lens.max()))[None] < lens[:, None]).long()
    for t in range(steps):
        nxt, keep = choose(t, G.logits(h).cpu(), live)
        if not keep or t + 1 == steps:
            break
        if len(keep) < len(live):
            idx = torch.tensor(keep)
            for c in caches:
                cache_select(c, idx)
            nxt, pos, mask = nxt[idx], pos[idx], mask[idx]
            live = [live[r] for r in keep]
        mask = torch.cat([mask, torch.ones(len(live), 1, dtype=torch.long)], 1)
        h = G.step(nxt, caches, pos, mask)
        pos = pos + 1


def greedy(G, prompts, new, eos=None, stop=None):
    """plain greedy continuations (lists of new ids); a sequence stops at eos, or after stop[b] tokens"""
    out = [[] for _ in prompts]

    def choose(t, lg, live):
        nxt = lg[:, :G.R.cfg.vocab_size].argmax(-1)
        keep = []
        for r, b in enumerate(live):
            out[b].append(int(nxt[r]))
            if int(nxt[r]) != eos and len(out[b]) < (stop[b] if stop else new):
                keep.append(r)
        return nxt, keep
    decode(G, prompts, new, choose)
    return out


def stop_cut(text):
    """ExLlamaV3 humaneval's end test on the completion so far: (text to keep, ended)"""
    if "```" in text:
        return text[:text.index("```")], True
    j = text.rfind("\n")
    if j >= 0 and text[j + 1:] != "" and not text[j + 1].isspace():
        return text[:j], True
    return text, False


def humaneval(G, tok, problems, max_tokens, log, min_tokens=6):
    eos = G.R.cfg.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    vocab = G.R.cfg.vocab_size
    texts = [tok.decode([i]) for i in range(min(vocab, len(tok)))]
    prompts, heal = [], []
    for tid, p in problems:
        ids = tok(p["prompt"], add_special_tokens=False).input_ids
        heal.append(tok.decode(ids[-1:]))
        prompts.append(ids[:-1])
    allow = {}
    for s in set(heal):
        a = torch.zeros(vocab, dtype=torch.bool)
        a[[i for i, t in enumerate(texts) if t.startswith(s)]] = True
        allow[s] = a
    log(f"{len(prompts)} prompts, {sum(map(len, prompts))} tokens; healed tails {sorted(set(heal))}")
    gen, done, clock = [[] for _ in prompts], {}, [time.time()]

    def choose(t, lg, live):
        lg = lg[:, :vocab]
        if t == 0:
            for r, b in enumerate(live):
                lg[r, ~allow[heal[b]]] = -float("inf")
        if t < min_tokens:
            lg[:, list(eos)] = -float("inf")
        nxt = lg.argmax(-1)
        keep = []
        for r, b in enumerate(live):
            gen[b].append(int(nxt[r]))
            text = tok.decode(gen[b])
            text = text[len(heal[b]):] if text.startswith(heal[b]) else text
            text, end = stop_cut(text)
            if end or int(nxt[r]) in eos or t + 1 == max_tokens:
                done[b] = "    " + text.strip()
            else:
                keep.append(r)
        log(f"step {t}: {len(live)} live, {len(done)}/{len(prompts)} done, {time.time() - clock[0]:.1f}s")
        clock[0] = time.time()
        return nxt, keep
    decode(G, prompts, max_tokens, choose)
    return [{"task_id": problems[b][0], "completion": done[b]} for b in range(len(prompts))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hf"); ap.add_argument("out"); ap.add_argument("output", nargs="?")
    ap.add_argument("--act-bits", type=int, default=8); ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--problems", help="human-eval's HumanEval.jsonl.gz"); ap.add_argument("--prompt-file"); ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    log = lambda *s: print(time.strftime("%H:%M:%S"), *s, file=sys.stderr, flush=True)
    from transformers import PreTrainedTokenizerFast
    tok = PreTrainedTokenizerFast.from_pretrained(a.hf)
    R = Run(a.hf, a.out, a.device)
    G = Gen(R, a.act_bits, a.device, log)
    if a.prompt_file:
        ids = tok(open(a.prompt_file).read(), return_tensors="pt").input_ids[0].tolist()
        print(tok.decode(ids + greedy(G, [ids], a.new, R.cfg.eos_token_id)[0]))
        return
    with gzip.open(a.problems, "rt") as f:
        probs = [(p["task_id"], p) for p in (json.loads(l) for l in f if l.strip())][: a.limit or None]
    t0 = time.time()
    rows = humaneval(G, tok, probs, a.max_tokens, log)
    with open(a.output, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    log(f"{len(rows)} samples to {a.output} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
