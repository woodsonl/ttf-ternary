"""ttf.bailing on a tiny random bailing_hybrid converted by ttfconv.bailing.convert (CPU, fp32; needs ttf-conversion on
the path). Stage 1: the layer-major student without activation quantisation reproduces the converter's own held-out
ternary loss. Stage 2: the adapter trainer's step 0 is that loss (the adapters start at zero), its distillation loss
falls, and the trained adapters bring the students' held-out stream closer to the teachers' (a random tiny model's
token loss sits at log(vocab) for both, so the stream is the measure here); the evaluator reads them back."""
import json
import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
C = pytest.importorskip("ttfconv.bailing.convert")
from transformers import CONFIG_MAPPING
from ttfconv.arch import hf_class

from ttf.bailing import eval as E, train as TR

SEQ, EVAL = 32, 2


@pytest.fixture(scope="module")
def conv(tmp_path_factory):
    if "bailing_hybrid" not in CONFIG_MAPPING:
        pytest.skip("transformers has no bailing_hybrid")
    from safetensors.torch import save_file
    d = tmp_path_factory.mktemp("bailing")
    json.dump(dict(hidden_size=128, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                   num_key_value_heads=4, head_dim=32, qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32,
                   kv_lora_rank=32, layer_group_size=3, first_k_dense_replace=1, moe_intermediate_size=64,
                   num_local_experts=4, num_experts_per_tok=2, n_group=1, topk_group=1, vocab_size=512,
                   max_position_embeddings=512, pad_token_id=0, eos_token_id=1, kda_lower_bound=-5),
              open(d / "config.json", "w"))
    cfg = C.load_config(str(d))
    torch.manual_seed(0)
    m = hf_class("bailing_hybrid")(cfg).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith("layernorm.weight") or n == "model.norm.weight":
                p.normal_(1.0, 0.2)
    save_file(m.state_dict(), str(d / "model.safetensors"))
    np.random.default_rng(0).integers(2, 512, 8192, dtype=np.uint32).tofile(d / "data.bin")
    out = d / "out"
    C.main([str(d), str(d / "data.bin"), str(out), "--windows", "4", "--seq", str(SEQ), "--eval-windows", str(EVAL),
            "--mb", "2", "--rank", "4", "--chunk", "2", "--experts-pass", "2", "--device", "cpu"])
    return d, out, json.load(open(out / "eval.json"))


def test_student_parity(conv):
    d, out, ev = conv
    loss = E.main([str(d), str(out), str(d / "data.bin"), "--act-bits", "0", "--device", "cpu"])
    assert abs(loss - ev["ternary"]) < 1e-4 * ev["ternary"], (loss, ev)
    q = E.main([str(d), str(out), str(d / "data.bin"), "--act-bits", "8", "--device", "cpu"])
    assert abs(q - ev["ternary"]) < 0.05 * ev["ternary"], (q, ev)        # int8 activations: close, not equal


def test_adapter_training(conv, tmp_path):
    d, out, ev = conv
    curve = TR.main([str(d), str(out), str(d / "data.bin"), str(tmp_path), "--steps", "12", "--batch", "4",
                     "--eval-every", "12", "--lr", "1e-2", "--min-lr", "1e-3", "--warmup", "2", "--rank", "4",
                     "--device", "cpu"])
    held = [c["held_out"] for c in curve if "held_out" in c]
    kd = [c["kd"] for c in curve if "kd" in c]
    assert abs(held[0] - ev["ternary"]) < 1e-4 * ev["ternary"], (held, ev)
    assert np.mean(kd[-4:]) < np.mean(kd[:4]), kd
    R = E.Run(str(d), str(out), "cpu")
    ids = R.held_out(str(d / "data.bin"))
    n = R.cfg.num_hidden_layers
    t = E.stream([TR.teacher(R.rd, R.cfg, i, C.fold_rules(R.cfg), R.Q) for i in range(n)], R.embed(ids), "cpu")
    err = lambda ad: float((E.stream((R.layer(i, 0, ad) for i in range(n)), R.embed(ids), "cpu") - t).norm() / t.norm())
    assert err(str(tmp_path)) < err(None)
    again = E.main([str(d), str(out), str(d / "data.bin"), "--act-bits", "0", "--adapters", str(tmp_path),
                    "--device", "cpu"])
    assert abs(again - held[-1]) < 1e-4 * held[-1], (again, held)


def test_ngram_table(conv):
    """the n-gram table on a frozen student: gradient distillation lowers the KL and brings the final stream closer to
    the teacher's on its training windows; the closed form reads back its own buckets at the injection layer; ngram.main
    runs end to end with full coverage of its own training windows"""
    from types import SimpleNamespace
    from ttf.bailing import ngram as NG
    d, out, ev = conv
    R = E.Run(str(d), str(out), "cpu")
    ids = R.held_out(str(d / "data.bin"))
    n, rules, D, V = R.cfg.num_hidden_layers, C.fold_rules(R.cfg), R.cfg.hidden_size, R.cfg.vocab_size
    T = [TR.teacher(R.rd, R.cfg, i, rules, R.Q) for i in range(n)]
    S = [R.layer(i, 0) for i in range(n)]
    fwd = lambda L, h, tabs, lo, hi: NG.forward(R, L.__getitem__, h, ids, tabs, "cpu", 2, lo, hi)
    tf, t2 = fwd(T, R.embed(ids), {}, 0, n), fwd(T, R.embed(ids), {}, 0, 2)
    x0 = fwd(S, R.embed(ids), {}, 0, 2)
    err = lambda tabs: float((fwd(S, x0.clone(), tabs, 2, n) - tf).norm() / tf.norm())
    tabs = {2: NG.Table(4096, D, V)}
    a = SimpleNamespace(seed=0, steps=20, batch=2, mb=2, lr=1e-3, warmup=2, device="cpu")
    kl = NG.train(R, S, tabs, x0, tf, ids, a, print)
    assert np.mean(kl[-5:]) < np.mean(kl[:5]), kl
    assert err(tabs) < err({})
    tab = NG.Table(4096, D, V).fit(t2, x0, ids, 0.0)
    assert float((tab.add_to(x0.clone(), ids) - t2).norm()) < 0.9 * float((x0 - t2).norm())
    res = NG.main([str(d), str(out), str(d / "data.bin"), "--conv-data", str(d / "data.bin"), "--tokens", str(8 * SEQ),
                   "--hold", str(4 * SEQ), "--eval-windows", "2", "--cfg", "2/4096", "--cfg", "1+4/2048", "--steps", "3",
                   "--batch", "2", "--lr", "1e-3", "--device", "cpu"])
    assert len(res) == 2 and res[0]["seen"]["train"] == {2: 1.0, 3: 1.0} and res[0]["hit"]["train"] == {2: 1.0, 3: 1.0}
    assert all(np.isfinite(v) for r in res for v in r["loss"].values())


def test_cached_greedy(conv):
    """the cached, batched decoder (prompts of different lengths prefilled alone, merged, one leaving the batch early)
    gives every prompt the greedy continuation of recomputing the whole sequence per token (without activation
    quantisation: int8 rounding turns the kernels' 1e-7 differences into flipped codes on this random model)"""
    from ttf.bailing import humaneval as H
    d, out, _ = conv
    R = E.Run(str(d), str(out), "cpu")
    G = H.Gen(R, 0, "cpu", log=lambda *s: None)
    data = np.fromfile(d / "data.bin", dtype=np.uint32).astype(np.int64)
    prompts = [data[:7].tolist(), data[100:111].tolist(), data[200:203].tolist()]
    new, stop = 6, [6, 3, 6]
    got = H.greedy(G, prompts, new, stop=stop)
    for p, g, n in zip(prompts, got, stop):
        ids, ref = list(p), []
        for _ in range(n):
            hs = E.stream(G.layers, R.embed(torch.tensor([ids])), "cpu")
            ref.append(int(R.logits(hs[0, -1:])[:, :R.cfg.vocab_size].argmax(-1)))
            ids.append(ref[-1])
        assert g == ref, (p, g, ref)


def test_streamed_teachers(conv, tmp_path):
    """the teachers read per layer and run on the unrotated stream train as the folded teachers do"""
    d, out, _ = conv
    args = [str(d), str(out), str(d / "data.bin")]
    kw = ["--steps", "3", "--batch", "2", "--eval-every", "3", "--rank", "4", "--device", "cpu"]
    a = TR.main(args + [str(tmp_path / "a")] + kw)
    b = TR.main(args + [str(tmp_path / "b")] + kw + ["--stream-teachers"])
    for x, y in zip(a, b):
        for k in ("kd", "held_out"):
            if k in x:
                assert abs(x[k] - y[k]) < 1e-4 * abs(x[k]), (k, a, b)



def test_scale_tuning(conv, tmp_path):
    """--tune scales trains only the ternary row and column scales and the norm weights: step 0 is the converter's
    ternary loss, the layer loss falls, the stream moves toward the teachers', and the evaluator reads the tensors back.
    Adapters trained on top (--init) start from the tuned model and save its tensors unchanged beside their own."""
    d, out, ev = conv
    args = [str(d), str(out), str(d / "data.bin")]
    kw = ["--steps", "12", "--batch", "4", "--eval-every", "12", "--lr", "1e-2", "--min-lr", "1e-3", "--warmup", "2",
          "--device", "cpu"]
    sc, ad = tmp_path / "scales", tmp_path / "ad"
    curve = TR.main(args + [str(sc)] + kw + ["--tune", "scales"])
    held = [c["held_out"] for c in curve if "held_out" in c]
    kd = [c["kd"] for c in curve if "kd" in c]
    assert abs(held[0] - ev["ternary"]) < 1e-4 * ev["ternary"], (held, ev)
    assert np.mean(kd[-4:]) < np.mean(kd[:4]), kd
    a0 = torch.load(sc / "A0.pt", weights_only=True)
    assert a0 and all(k.endswith(("row_scale", "col_scale", "norm.weight")) for k in a0), sorted(a0)
    assert any(k.endswith("row_scale") for k in a0) and any(k.endswith("norm.weight") for k in a0), sorted(a0)
    R = E.Run(str(d), str(out), "cpu")
    ids = R.held_out(str(d / "data.bin"))
    n = R.cfg.num_hidden_layers
    t = E.stream([TR.teacher(R.rd, R.cfg, i, C.fold_rules(R.cfg), R.Q) for i in range(n)], R.embed(ids), "cpu")
    err = lambda a: float((E.stream((R.layer(i, 0, a) for i in range(n)), R.embed(ids), "cpu") - t).norm() / t.norm())
    assert err(str(sc)) < err(None)
    again = E.main(args + ["--act-bits", "0", "--adapters", str(sc), "--device", "cpu"])
    assert abs(again - held[-1]) < 1e-4 * held[-1], (again, held)
    curve2 = TR.main(args + [str(ad)] + kw + ["--rank", "4", "--init", str(sc)])
    held2 = [c["held_out"] for c in curve2 if "held_out" in c]
    assert abs(held2[0] - held[-1]) < 1e-4 * held[-1], (held2, held)
    a1 = torch.load(ad / "A0.pt", weights_only=True)
    assert all(torch.equal(a1[k], v) for k, v in a0.items()) and any(".lora" in k for k in a1), sorted(a1)
    final = E.main(args + ["--act-bits", "0", "--adapters", str(ad), "--device", "cpu"])
    assert abs(final - held2[-1]) < 1e-4 * held2[-1], (final, held2)

def test_loop_adapter(conv, tmp_path):
    """the loop adapter at zero is the stock model, LoopCD included; the streamed gradient matches autograd through the
    whole looped model; training on the ternary students lowers the next-token loss, and the saved adapter reads back"""
    import torch.nn.functional as F
    from ttf.bailing import loop as LP
    d, out, ev = conv
    args = [str(d), str(out), str(d / "data.bin")]
    z = LP.main(args + [str(tmp_path / "z"), "--steps", "0", "--rank", "4", "--device", "cpu"])
    for b in ("ternary", "float"):
        e = z["eval"][b]
        assert abs(e["stock"] - ev[b]) < 1e-4 * ev[b], (b, e, ev)
        assert abs(e["loop_w0"] - e["stock"]) < 1e-6 * ev[b] and abs(e["loop_w0.3"] - e["stock"]) < 1e-6 * ev[b], e

    R = E.Run(str(d), str(out), "cpu")
    lp = LP.Loop(LP.layers(R, "ternary"), LP.default_core(R.cfg.num_hidden_layers), 4, R.cfg.hidden_size)
    torch.manual_seed(1)
    with torch.no_grad():
        lp.g.uniform_(0.2, 0.8)
        for p in lp.params()[1:]:
            p.add_(0.05 * torch.randn_like(p))
    ids = R.held_out(str(d / "data.bin"))
    loss = LP.step(R, lp, ids, "cpu", 1)
    got = [p.grad.clone() for p in lp.params()]
    for p in lp.params():
        p.grad = None
    h = R.embed(ids)
    with torch.no_grad():
        for i in lp.pre:
            h = LP.run(lp.Ls[i], h)
        lp.set(lp.core, False)
        for i in lp.core:
            h = LP.run(lp.Ls[i], h)
    h1 = h
    lp.set(lp.core, True); lp.set(lp.coda, True)
    for i in lp.core:
        h = LP.run(lp.Ls[i], h)
    h = h1 + lp.g * (h - h1)
    for i in lp.coda:
        h = LP.run(lp.Ls[i], h)
    zz = R.logits(h)
    ref = F.cross_entropy(zz[:, :-1].reshape(-1, zz.shape[-1]), ids[:, 1:].reshape(-1))
    ref.backward()
    assert abs(float(ref) - loss) < 1e-5 * loss, (float(ref), loss)
    for p, g in zip(lp.params(), got):
        assert torch.allclose(p.grad, g, rtol=1e-3, atol=1e-6 * float(p.grad.abs().max())), \
            float((p.grad - g).abs().max())

    kw = ["--rank", "4", "--eval-bases", "ternary", "--device", "cpu"]
    r = LP.main(args + [str(tmp_path / "t"), "--steps", "16", "--batch", "4", "--lr", "1e-2", "--min-lr", "1e-3",
                        "--warmup", "2"] + kw)
    ls = [c["loss"] for c in r["curve"]]
    assert np.mean(ls[-4:]) < np.mean(ls[:4]), ls
    again = LP.main(args + [str(tmp_path / "b"), "--load", str(tmp_path / "t" / "loop.pt")] + kw)
    for k, v in r["eval"]["ternary"].items():
        assert abs(again["eval"]["ternary"][k] - v) < 1e-6 * v, (k, again, r)
