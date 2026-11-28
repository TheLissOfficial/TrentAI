#!/usr/bin/env python3
"""
mini_llm.py - un piccolo GPT (decoder-only Transformer) addestrabile da zero.

* Solo NumPy: nessuna API, nessun framework, nessuna rete.
* Backpropagation scritta a mano, ottimizzatore AdamW, scheduler coseno.
* Tokenizzazione a livello di carattere.

Uso:
    python mini_llm.py gradcheck
    python mini_llm.py train    --data corpus.txt --steps 3000 --out modello.npz
    python mini_llm.py train    --data corpus.txt --resume modello.npz --steps 2000 --out modello.npz
    python mini_llm.py generate --model modello.npz --prompt "Il " --n 400 --temp 0.8
"""
import argparse
import json
import math
import sys
import time

import numpy as np

SQRT_2_PI = 0.7978845608028654


# --------------------------------------------------------------------------
# Funzioni di base (forward + backward)
# --------------------------------------------------------------------------
def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(SQRT_2_PI * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    u = SQRT_2_PI * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * SQRT_2_PI * (1.0 + 3 * 0.044715 * x * x)


def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    rstd = 1.0 / np.sqrt((xc * xc).mean(-1, keepdims=True) + eps)
    xhat = xc * rstd
    return xhat * g + b, (xhat, rstd)


def ln_bwd(dy, cache, g):
    xhat, rstd = cache
    dxhat = dy * g
    dx = rstd * (dxhat - dxhat.mean(-1, keepdims=True)
                 - xhat * (dxhat * xhat).mean(-1, keepdims=True))
    dg = (dy * xhat).reshape(-1, dy.shape[-1]).sum(0)
    db = dy.reshape(-1, dy.shape[-1]).sum(0)
    return dx, dg, db


def lin_bwd(x, dy, w):
    """y = x @ w + b  ->  (dx, dw, db)"""
    x2 = x.reshape(-1, x.shape[-1])
    dy2 = dy.reshape(-1, dy.shape[-1])
    return dy @ w.T, x2.T @ dy2, dy2.sum(0)


# --------------------------------------------------------------------------
# Modello
# --------------------------------------------------------------------------
class GPT:
    def __init__(self, vocab_size, block_size=64, n_layer=2, n_head=4, n_embd=64,
                 seed=0, dtype=np.float32):
        assert n_embd % n_head == 0
        self.cfg = dict(vocab_size=vocab_size, block_size=block_size, n_layer=n_layer,
                        n_head=n_head, n_embd=n_embd)
        self.dtype = dtype
        rng = np.random.default_rng(seed)
        V, T, L, D = vocab_size, block_size, n_layer, n_embd

        def w(*shape, scale=0.02):
            return (rng.standard_normal(shape) * scale).astype(dtype)

        def z(*shape):
            return np.zeros(shape, dtype)

        def o(*shape):
            return np.ones(shape, dtype)

        p = {"wte": w(V, D), "wpe": w(T, D)}
        for l in range(L):
            p[f"l{l}.ln1.g"], p[f"l{l}.ln1.b"] = o(D), z(D)
            p[f"l{l}.qkv.w"], p[f"l{l}.qkv.b"] = w(D, 3 * D), z(3 * D)
            p[f"l{l}.proj.w"], p[f"l{l}.proj.b"] = w(D, D, scale=0.02 / math.sqrt(2 * L)), z(D)
            p[f"l{l}.ln2.g"], p[f"l{l}.ln2.b"] = o(D), z(D)
            p[f"l{l}.fc1.w"], p[f"l{l}.fc1.b"] = w(D, 4 * D), z(4 * D)
            p[f"l{l}.fc2.w"], p[f"l{l}.fc2.b"] = w(4 * D, D, scale=0.02 / math.sqrt(2 * L)), z(D)
        p["lnf.g"], p["lnf.b"] = o(D), z(D)
        p["head.w"] = w(D, V)
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0
        self.cache = None

    def n_params(self):
        return sum(v.size for v in self.p.values())

    # ---------------------------------------------------------------- forward
    def forward(self, idx, targets=None):
        c = self.cfg
        p = self.p
        B, T = idx.shape
        assert T <= c["block_size"]
        D, H, L = c["n_embd"], c["n_head"], c["n_layer"]
        hd = D // H
        scale = 1.0 / math.sqrt(hd)
        mask = np.tril(np.ones((T, T), dtype=bool))

        x = p["wte"][idx] + p["wpe"][:T]
        layers = []
        for l in range(L):
            s = {}
            h, s["ln1"] = ln_fwd(x, p[f"l{l}.ln1.g"], p[f"l{l}.ln1.b"])
            qkv = h @ p[f"l{l}.qkv.w"] + p[f"l{l}.qkv.b"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q, k, v = [a.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for a in (q, k, v)]
            att = (q @ k.transpose(0, 1, 3, 2)) * scale
            att = np.where(mask, att, -1e9)
            att = att - att.max(-1, keepdims=True)
            pr = np.exp(att)
            pr /= pr.sum(-1, keepdims=True)
            om = (pr @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + om @ p[f"l{l}.proj.w"] + p[f"l{l}.proj.b"]
            h2, s["ln2"] = ln_fwd(x, p[f"l{l}.ln2.g"], p[f"l{l}.ln2.b"])
            f = h2 @ p[f"l{l}.fc1.w"] + p[f"l{l}.fc1.b"]
            gl = gelu(f)
            x = x + gl @ p[f"l{l}.fc2.w"] + p[f"l{l}.fc2.b"]
            s.update(h=h, q=q, k=k, v=v, pr=pr, om=om, h2=h2, f=f, gl=gl)
            layers.append(s)
        xf, lnf = ln_fwd(x, p["lnf.g"], p["lnf.b"])
        logits = xf @ p["head.w"]
        self.cache = dict(idx=idx, layers=layers, xf=xf, lnf=lnf)
        if targets is None:
            return logits

        z = logits - logits.max(-1, keepdims=True)
        probs = np.exp(z)
        probs /= probs.sum(-1, keepdims=True)
        bi, ti = np.arange(B)[:, None], np.arange(T)[None, :]
        loss = float(-np.log(probs[bi, ti, targets] + 1e-12).mean())
        self.cache.update(probs=probs, targets=targets)
        return logits, loss

    # --------------------------------------------------------------- backward
    def backward(self):
        c, p, ch = self.cfg, self.p, self.cache
        D, H, L = c["n_embd"], c["n_head"], c["n_layer"]
        hd = D // H
        scale = 1.0 / math.sqrt(hd)
        idx, targets, probs = ch["idx"], ch["targets"], ch["probs"]
        B, T = idx.shape
        g = {}

        dlogits = probs.copy()
        bi, ti = np.arange(B)[:, None], np.arange(T)[None, :]
        dlogits[bi, ti, targets] -= 1.0
        dlogits /= (B * T)

        dxf, g["head.w"], _ = lin_bwd(ch["xf"], dlogits, p["head.w"])
        dx, g["lnf.g"], g["lnf.b"] = ln_bwd(dxf, ch["lnf"], p["lnf.g"])

        for l in reversed(range(L)):
            s = ch["layers"][l]
            # --- MLP
            dgl, g[f"l{l}.fc2.w"], g[f"l{l}.fc2.b"] = lin_bwd(s["gl"], dx, p[f"l{l}.fc2.w"])
            df = dgl * gelu_grad(s["f"])
            dh2, g[f"l{l}.fc1.w"], g[f"l{l}.fc1.b"] = lin_bwd(s["h2"], df, p[f"l{l}.fc1.w"])
            dln, g[f"l{l}.ln2.g"], g[f"l{l}.ln2.b"] = ln_bwd(dh2, s["ln2"], p[f"l{l}.ln2.g"])
            dx = dx + dln
            # --- Attention
            dom, g[f"l{l}.proj.w"], g[f"l{l}.proj.b"] = lin_bwd(s["om"], dx, p[f"l{l}.proj.w"])
            do = dom.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            pr = s["pr"]
            dpr = do @ s["v"].transpose(0, 1, 3, 2)
            dv = pr.transpose(0, 1, 3, 2) @ do
            datt = pr * (dpr - (dpr * pr).sum(-1, keepdims=True)) * scale
            dq = datt @ s["k"]
            dk = datt.transpose(0, 1, 3, 2) @ s["q"]
            merge = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, D)
            dqkv = np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)
            dh, g[f"l{l}.qkv.w"], g[f"l{l}.qkv.b"] = lin_bwd(s["h"], dqkv, p[f"l{l}.qkv.w"])
            dln, g[f"l{l}.ln1.g"], g[f"l{l}.ln1.b"] = ln_bwd(dh, s["ln1"], p[f"l{l}.ln1.g"])
            dx = dx + dln

        g["wpe"] = np.zeros_like(p["wpe"])
        g["wpe"][:T] = dx.sum(0)
        g["wte"] = np.zeros_like(p["wte"])
        np.add.at(g["wte"], idx, dx)
        return g

    # -------------------------------------------------------------- optimizer
    def step(self, grads, lr, b1=0.9, b2=0.95, eps=1e-8, wd=0.1, clip=1.0):
        gn = math.sqrt(sum(float((x.astype(np.float64) ** 2).sum()) for x in grads.values()))
        if clip and gn > clip:
            f = clip / (gn + 1e-6)
            grads = {k: x * f for k, x in grads.items()}
        self.t += 1
        for k, gr in grads.items():
            m, v = self.m[k], self.v[k]
            m *= b1
            m += (1 - b1) * gr
            v *= b2
            v += (1 - b2) * gr * gr
            mh = m / (1 - b1 ** self.t)
            vh = v / (1 - b2 ** self.t)
            if self.p[k].ndim >= 2 and k not in ("wte", "wpe"):
                self.p[k] *= (1 - lr * wd)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)
        return gn

    # --------------------------------------------------------------- sampling
    def generate(self, ids, n, temp=0.8, top_k=None, seed=None, stop=None):
        """Genera n token; se `stop` (lista di id) compare in coda, si ferma."""
        rng = np.random.default_rng(seed)
        ids = list(ids)
        bs = self.cfg["block_size"]
        n0 = len(ids)
        for _ in range(n):
            if stop and len(ids) - n0 >= len(stop) and ids[-len(stop):] == stop:
                break
            ctx = np.array(ids[-bs:])[None, :]
            logits = self.forward(ctx)[0, -1].astype(np.float64) / max(temp, 1e-6)
            if top_k:
                kth = np.sort(logits)[-min(top_k, len(logits))]
                logits[logits < kth] = -np.inf
            pr = np.exp(logits - logits.max())
            pr /= pr.sum()
            ids.append(int(rng.choice(len(pr), p=pr)))
        return ids

    # ------------------------------------------------------------ checkpoints
    def save(self, path, chars):
        np.savez(path, __cfg__=np.array(json.dumps(self.cfg)),
                 __chars__=np.array("".join(chars)), **self.p)

    @staticmethod
    def load(path):
        d = np.load(path, allow_pickle=False)
        cfg = json.loads(str(d["__cfg__"]))
        chars = list(str(d["__chars__"]))
        model = GPT(**cfg)
        for k in model.p:
            model.p[k] = d[k].astype(model.dtype)
        model.m = {k: np.zeros_like(v) for k, v in model.p.items()}
        model.v = {k: np.zeros_like(v) for k, v in model.p.items()}
        return model, chars


# --------------------------------------------------------------------------
# Comandi
# --------------------------------------------------------------------------
def cmd_gradcheck(_):
    """Confronta i gradienti analitici con quelli numerici (float64)."""
    rng = np.random.default_rng(1)
    m = GPT(vocab_size=11, block_size=8, n_layer=2, n_head=2, n_embd=8, dtype=np.float64)
    for k in m.p:  # parametri non banali, cosi' il test e' significativo
        m.p[k] += rng.standard_normal(m.p[k].shape) * 0.1
    idx = rng.integers(0, 11, (3, 8))
    tgt = rng.integers(0, 11, (3, 8))
    _, _ = m.forward(idx, tgt)
    grads = m.backward()
    worst = 0.0
    for k, g in grads.items():
        flat = m.p[k].reshape(-1)
        for i in rng.choice(flat.size, min(4, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + 1e-5
            lp = m.forward(idx, tgt)[1]
            flat[i] = old - 1e-5
            lm = m.forward(idx, tgt)[1]
            flat[i] = old
            num, ana = (lp - lm) / 2e-5, g.reshape(-1)[i]
            # errore misto: evita falsi allarmi dove il gradiente vero e' ~0
            # (es. bias delle key: la softmax e' invariante allo shift)
            err = abs(num - ana) / (abs(num) + abs(ana) + 1e-4)
            worst = max(worst, err)
    print(f"errore relativo massimo: {worst:.2e}  ->", "OK" if worst < 1e-5 else "PROBLEMA")
    return 0 if worst < 1e-5 else 1


def get_batch(data, B, T, rng):
    ix = rng.integers(0, len(data) - T - 1, B)
    x = np.stack([data[i:i + T] for i in ix])
    y = np.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


def load_text(path):
    """Testo semplice, oppure .jsonl di conversazioni ({"messages": [...]}) trasformate in
    blocchi 'Utente: ...\\nBepi: ...\\n\\n' (formato di training/data/bepi_dialect.jsonl)."""
    raw = open(path, encoding="utf-8").read()
    if not path.endswith(".jsonl"):
        return raw
    names = {"user": "Utente", "assistant": "Bepi"}
    blocks = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        blocks.append("".join(f"{names[m['role']]}: {m['content'].strip()}\n"
                              for m in msgs if m["role"] in names) + "\n")
    return "".join(blocks)


def cmd_train(a):
    text = load_text(a.data)
    if a.resume:
        model, chars = GPT.load(a.resume)
        print(f"ripreso da {a.resume}")
    else:
        chars = sorted(set(text))
        model = GPT(len(chars), a.block, a.layers, a.heads, a.dim, seed=a.seed)
    stoi = {ch: i for i, ch in enumerate(chars)}
    unknown = sorted(set(text) - set(stoi))
    if unknown:
        print("attenzione: caratteri fuori vocabolario ignorati:", "".join(unknown))
    data = np.array([stoi[ch] for ch in text if ch in stoi], dtype=np.int64)
    T = model.cfg["block_size"]
    n_val = max(T + 2, len(data) // 10)
    train, val = data[:-n_val], data[-n_val:]
    if len(train) <= T + 1:
        sys.exit("testo troppo corto per il block_size scelto")
    print(f"{len(text):,} caratteri | vocabolario {len(chars)} | parametri {model.n_params():,}")

    rng = np.random.default_rng(a.seed + 1)
    warm = min(100, a.steps // 10)
    t0 = time.time()
    best = float("inf")
    for it in range(1, a.steps + 1):
        lr = a.lr * it / warm if it <= warm else \
            a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, a.steps - warm))))
        x, y = get_batch(train, a.batch, T, rng)
        _, loss = model.forward(x, y)
        model.step(model.backward(), lr)
        if it % a.eval_every == 0 or it == a.steps:
            vl = np.mean([model.forward(*get_batch(val, a.batch, T, rng))[1] for _ in range(20)])
            tag = ""
            if vl < best:  # salva solo il checkpoint migliore sulla validation (anti-overfitting)
                best = vl
                model.save(a.out, chars)
                tag = " *"
            print(f"step {it:5d} | train {loss:.3f} | val {vl:.3f} | {time.time() - t0:5.0f}s{tag}", flush=True)
    print(f"migliore val {best:.3f} -> salvato: {a.out}")


def cmd_generate(a):
    model, chars = GPT.load(a.model)
    stoi = {ch: i for i, ch in enumerate(chars)}
    ids = [stoi[ch] for ch in a.prompt if ch in stoi] or [0]
    out = model.generate(ids, a.n, a.temp, a.top_k, a.seed)
    print("".join(chars[i] for i in out))


def cmd_ask(a):
    """Fa una domanda a un modello addestrato su conversazioni (formato Utente/Bepi)."""
    model, chars = GPT.load(a.model)
    stoi = {ch: i for i, ch in enumerate(chars)}
    enc = lambda s: [stoi[ch] for ch in s if ch in stoi]
    prompt = enc(f"Utente: {a.question.strip()}\nBepi:")
    out = model.generate(prompt, a.n, a.temp, a.top_k, a.seed, stop=enc("\n\n"))
    print("".join(chars[i] for i in out[len(prompt):]).strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gradcheck").set_defaults(fn=cmd_gradcheck)

    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="modello.npz")
    t.add_argument("--resume")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--block", type=int, default=64)
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--dim", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--eval-every", type=int, default=250)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser("generate")
    g.add_argument("--model", default="modello.npz")
    g.add_argument("--prompt", default="")
    g.add_argument("--n", type=int, default=300)
    g.add_argument("--temp", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--seed", type=int, default=None)
    g.set_defaults(fn=cmd_generate)

    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--model", default="modello.npz")
    q.add_argument("--n", type=int, default=300)
    q.add_argument("--temp", type=float, default=0.6)
    q.add_argument("--top-k", type=int, default=None)
    q.add_argument("--seed", type=int, default=None)
    q.set_defaults(fn=cmd_ask)

    a = ap.parse_args()
    sys.exit(a.fn(a) or 0)


if __name__ == "__main__":
    main()
