"""
Y8arch (ヤーチ) - ゼロから作るミニLLM (約2000万 / 4000万 / 5000万パラメータ)

  python y8arch.py prepare     # データ取得・トークナイザ作成(最初の1回、全サイズ共通)
  python y8arch.py train 20m   # 学習(20m / 40m / 50m、省略すると50m)
  python y8arch.py chat 20m    # 会話
  python y8arch.py thread 20m  # スレ自動生成
"""
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIR = "y8arch_data"
TOK = f"{DIR}/tok.model"
BIN = f"{DIR}/train.bin"

VOCAB, SEQ = 8000, 128
SIZES = {                     # (DIM, LAYERS, HEADS, HIDDEN)
    "20m": (384, 10, 6, 1024),
    "40m": (512, 11, 8, 1408),
    "50m": (512, 14, 8, 1408),
}
SIZE = sys.argv[2].lower() if len(sys.argv) > 2 else "50m"
if SIZE not in SIZES:
    sys.exit("サイズは 20m / 40m / 50m から選んでね")
DIM, LAYERS, HEADS, HIDDEN = SIZES[SIZE]
CKPT = f"{DIR}/y8arch.pt" if SIZE == "50m" else f"{DIR}/y8arch_{SIZE}.pt"
BATCH, ACCUM = 32, 4          # VRAM不足なら BATCH=16, ACCUM=8
STEPS, LR, WARMUP = 50_000, 5e-4, 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- モデル ----------
def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(DIM), nn.RMSNorm(DIM)
        self.qkv = nn.Linear(DIM, DIM * 3, bias=False)
        self.out = nn.Linear(DIM, DIM, bias=False)
        self.up = nn.Linear(DIM, HIDDEN * 2, bias=False)
        self.down = nn.Linear(HIDDEN, DIM, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q, k, v = (t.view(B, T, HEADS, -1).transpose(1, 2)
                   for t in self.qkv(self.n1(x)).chunk(3, dim=-1))
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, DIM))
        g, h = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * h)


class Y8arch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(DIM)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, std=0.02)
        half = DIM // HEADS // 2
        freq = 1.0 / 10000 ** (torch.arange(half) / half)
        ang = torch.outer(torch.arange(SEQ), freq)
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos[:T], self.sin[:T])
        return F.linear(self.norm(x), self.emb.weight)


# ---------- データ準備 ----------
def prepare():
    import sentencepiece as spm
    from datasets import load_dataset

    os.makedirs(DIR, exist_ok=True)
    ds = load_dataset("p1atdev/open2ch", name="all-corpus-cleaned", split="train")

    def clean(dialogues):
        return [t.replace("\n", " ") for d in dialogues for t in d["content"]]

    if not os.path.exists(TOK):
        print("トークナイザを作成中...")
        sample = ds.shuffle(seed=42).select(range(min(500_000, len(ds))))
        spm.SentencePieceTrainer.train(
            sentence_iterator=(t for row in sample for t in clean([row["dialogue"]])),
            model_prefix=f"{DIR}/tok", vocab_size=VOCAB, model_type="unigram",
            user_defined_symbols=["<sep>"], character_coverage=0.9995,
        )
    sp = spm.SentencePieceProcessor(model_file=TOK)
    sep, bos, eos = sp.piece_to_id("<sep>"), sp.bos_id(), sp.eos_id()

    print("データを変換中...")
    total, done = 0, 0
    with open(BIN, "wb") as f:
        # 1万件ずつまとめて読み、全コアで並列にトークン化
        for chunk in ds.iter(batch_size=10_000):
            dialogues = chunk["dialogue"]
            encoded = iter(sp.encode(clean(dialogues), num_threads=os.cpu_count()))
            buf = []
            for d in dialogues:
                buf.append(bos)
                for _ in d["content"]:
                    buf += next(encoded)
                    buf.append(sep)
                buf.append(eos)
            np.array(buf, dtype=np.uint16).tofile(f)
            total += len(buf)
            done += len(dialogues)
            print(f"\r{done}/{len(ds)}", end="", flush=True)
    print(f"\n完了: {total:,} トークン")


# ---------- 学習 ----------
def train():
    torch.manual_seed(int(time.time()))
    data = np.memmap(BIN, dtype=np.uint16, mode="r")
    model = Y8arch().to(DEVICE)
    print(f"パラメータ数: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    start = 0
    if os.path.exists(CKPT):
        c = torch.load(CKPT, map_location=DEVICE)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        start = c["step"]
        print(f"{start}ステップから再開")

    def batch():
        ix = np.random.randint(0, len(data) - SEQ - 1, BATCH)
        x = torch.from_numpy(np.stack([data[i:i + SEQ + 1].astype(np.int64) for i in ix])).to(DEVICE)
        return x[:, :-1], x[:, 1:]

    def save(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)

    step, t0 = start, time.time()
    try:
        while step < STEPS:
            prog = (step - WARMUP) / (STEPS - WARMUP)
            lr = LR * (step + 1) / WARMUP if step < WARMUP else LR * (0.1 + 0.45 * (1 + math.cos(math.pi * prog)))
            for g in opt.param_groups:
                g["lr"] = lr
            for _ in range(ACCUM):
                x, y = batch()
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                scaler.scale(loss / ACCUM).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                sec = (time.time() - t0) / 100
                t0 = time.time()
                print(f"step {step}/{STEPS}  loss {loss.item():.3f}  残り約{sec * (STEPS - step) / 3600:.1f}時間")
            if step % 1000 == 0:
                save(step)
    except KeyboardInterrupt:
        print("\n中断して保存します")
    save(step)


# ---------- 会話 ----------
@torch.no_grad()
def generate(model, sp, history, temp=0.8):
    sep = sp.piece_to_id("<sep>")
    reply = []
    for _ in range(60):
        ctx = torch.tensor([(history + reply)[-SEQ:]], device=DEVICE)
        logits = model(ctx)[0, -1] / temp
        for t in set(reply):
            logits[t] -= 0.5          # 繰り返し防止
        if not sp.decode(reply).strip():   # 中身が出るまで黙らせない
            logits[[sp.unk_id(), sp.bos_id(), sp.eos_id(), sep]] = float("-inf")
        top, ids = logits.topk(40)
        nxt = ids[torch.multinomial(top.softmax(-1), 1)].item()
        if nxt in (sep, sp.eos_id()):
            break
        reply.append(nxt)
    return reply


# ---------- スレ自動生成 ----------
def thread():
    import random
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=TOK)
    sep = sp.piece_to_id("<sep>")
    model = Y8arch().to(DEVICE).eval()
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE)["model"])
    def ask(label, default, low):
        v = input(f"{label}(Enterで{default})> ").strip()
        return max(low, int(v)) if v.isdecimal() else default

    n_users = ask("住民の人数", 10, 2)     # 自演防止のため最低2人
    n_posts = ask("合計レス数", 30, 1)
    # 住民: ID と性格(温度)
    users = [("".join(random.choices("abcdefghjkmnpqrstuvwxyzABCDEFGH0123456789", k=4)),
              random.uniform(0.7, 1.1)) for _ in range(n_users)]

    title = input("スレタイ> ").strip()
    posts = [input(">>1 の本文> ").strip()]
    authors = [None]              # 各レスを書いた人のID
    print(f"\n【{title}】\n1 名無し: {posts[0]}")
    for n in range(2, n_posts + 1):
        # レス先: >>1か直近のレス
        k = 1 if n == 2 or random.random() < 0.35 else random.randint(max(2, n - 4), n - 1)
        chain = [title, posts[0]] + ([posts[k - 1]] if k > 1 else [])
        history = [sp.bos_id()]
        for text in chain:
            history += sp.encode(text) + [sep]
        uid, temp = random.choice([u for u in users if u[0] != authors[k - 1]])
        for _ in range(3):            # 同じレスが出たら引き直し
            text = sp.decode(generate(model, sp, history, temp))
            if text not in posts:
                break
        posts.append(text)
        authors.append(uid)
        print(f"{n} 名無し ID:{uid}\n  >>{k} {text}")


@torch.no_grad()
def chat():
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=TOK)
    sep = sp.piece_to_id("<sep>")
    model = Y8arch().to(DEVICE).eval()
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE)["model"])
    history = [sp.bos_id()]
    print(f"Y8arch {SIZE}起動 (reset で会話リセット、exit で終了)")
    while True:
        msg = input("あなた> ").strip()
        if msg == "exit":
            break
        if msg == "reset" or not msg:
            history = [sp.bos_id()]
            continue
        history += sp.encode(msg) + [sep]
        reply = generate(model, sp, history)
        history += reply + [sep]
        print(f"Y8arch> {sp.decode(reply)}")


if __name__ == "__main__":
    cmd = {"prepare": prepare, "train": train, "chat": chat, "thread": thread}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    cmd() if cmd else print(__doc__)