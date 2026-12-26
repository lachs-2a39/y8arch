"""
Y8arch (ヤーチ) - ゼロから作るミニLLM (約2000万 / 4000万 / 5000万 / 1億パラメータ)

  python y8arch.py prepare     # データ取得・トークナイザ作成(最初の1回、全サイズ共通)
  python y8arch.py train 20m   # 学習(20m / 40m / 50m / 100m、省略すると50m)
  python y8arch.py train 100m --from 50m  # 50mを引き継いで学習
  python y8arch.py chat 20m    # 会話
  python y8arch.py thread 20m  # スレ自動生成
  python y8arch.py export 50m  # 署名付きの公開用ファイルを作る
  python y8arch.py info 50m    # 学習や名前変更の履歴を見る
  python y8arch.py persona 50m          # IDになりきる自認を作る(名前もここで付ける)
  python y8arch.py multi A.pt B.pt      # 複数のモデルでスレを回す
  chat / thread / info はサイズの代わりに公開用ファイル(.pt)も指定できる
"""
import datetime
import hashlib
import html
import json
import math
import os
import random
import re
import secrets
import sys
import time
import urllib.request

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
    "100m": (512, 30, 8, 1408),   # 50mに層を足した形
}
SIZE = sys.argv[2] if len(sys.argv) > 2 else "50m"
PUBLIC = None                 # 公開用ファイルを指定して起動した場合
if SIZE.endswith(".pt"):
    PUBLIC = torch.load(SIZE, map_location="cpu", weights_only=True)
    SIZE = PUBLIC["meta"]["size"]
SIZE = SIZE.lower()
if SIZE not in SIZES:
    sys.exit("サイズは 20m / 40m / 50m / 100m から選んでね")
DIM, LAYERS, HEADS, HIDDEN = SIZES[SIZE]


def ckpt_path(size):
    return f"{DIR}/y8arch.pt" if size == "50m" else f"{DIR}/y8arch_{size}.pt"


CKPT = ckpt_path(SIZE)
BATCH, ACCUM = 32, 4          # VRAM不足なら BATCH=16, ACCUM=8
if SIZE == "100m":
    BATCH, ACCUM = 16, 8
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
        self.heads = HEADS

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(self.n1(x)).chunk(3, dim=-1))
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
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


# ---------- メタデータと署名 ----------
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def new_meta():
    return {"id": secrets.token_hex(3), "size": SIZE, "history": []}


def add_event(meta, text):
    meta["history"].append([now(), text])


def signed_bytes(pack):
    """署名の対象: メタデータ + トークナイザ + 重み"""
    h = hashlib.sha256()
    h.update(json.dumps(pack["meta"], sort_keys=True, ensure_ascii=False).encode())
    h.update(pack["tok"].numpy().tobytes())
    for name in sorted(pack["model"]):
        h.update(name.encode())
        h.update(pack["model"][name].cpu().numpy().tobytes())
    return h.digest()


def fingerprint(pub_hex):
    return hashlib.sha256(bytes.fromhex(pub_hex)).hexdigest()[:16]


def verify(pack):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pack["public_key"]))
        key.verify(bytes.fromhex(pack["signature"]), signed_bytes(pack))
    except (InvalidSignature, KeyError, ValueError):
        sys.exit("署名が合わないよ。ファイルが書き換えられたか壊れているので中止します")


def banner(meta):
    """起動時の名札"""
    print("=" * 40)
    print(f"ブランド: {meta.get('brand') or '(なし)'}")
    print(f"モデル名: {meta.get('model_name') or '(なし)'}")
    print(f"サイズ  : {meta.get('size', SIZE)}   ID: {meta.get('id', '-')}")


def export():
    if PUBLIC:
        sys.exit("公開用ファイルは作り直せないよ。サイズを指定してね")
    c = torch.load(CKPT, map_location="cpu")
    meta = c.get("meta") or new_meta()
    author = input("あなたの名前> ").strip()
    if not author:
        sys.exit("名前が必要だよ")
    meta["author"] = author
    if not meta.get("persona"):
        meta.pop("brand", None)
        meta.pop("model_name", None)
        print("名前(ブランド・モデル名)は persona で自認を作ったモデルだけに付けられるよ")
    add_event(meta, f"公開用ファイルを作成 (作者: {author})")
    c["meta"] = meta
    torch.save(c, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
    sign_and_save(meta, c["model"])


def sign_and_save(meta, weights):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    keyfile = f"{DIR}/sign.key"      # 秘密鍵。人に渡さない
    if os.path.exists(keyfile):
        key = Ed25519PrivateKey.from_private_bytes(open(keyfile, "rb").read())
    else:
        key = Ed25519PrivateKey.generate()
        with open(keyfile, "wb") as f:
            f.write(key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                      serialization.NoEncryption()))
    pack = {"meta": meta, "model": {k: v.cpu() for k, v in weights.items()},
            "tok": torch.tensor(list(open(TOK, "rb").read()), dtype=torch.uint8)}
    pack["public_key"] = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    pack["signature"] = key.sign(signed_bytes(pack)).hex()

    def safe(t):
        return re.sub(r'[\\/:*?"<>|\s]+', "_", t)

    if meta.get("model_name"):
        parts = ["y8arch", safe(meta.get("brand", "")), safe(meta["model_name"]), SIZE]
    else:
        parts = ["y8arch", SIZE, meta["id"]]
    out = "-".join(p for p in parts if p) + ".pt"
    torch.save(pack, out)
    print(f"{out} を作ったよ (鍵ID: {fingerprint(pack['public_key'])})")


def info():
    c = PUBLIC or torch.load(CKPT, map_location="cpu")
    if PUBLIC:
        verify(PUBLIC)
        print("署名OK")
    m = c.get("meta")
    if not m:
        print("記録はまだないよ(次の学習からつきます)")
        return
    for k, label in (("id", "ID"), ("size", "サイズ"), ("brand", "ブランド"),
                     ("model_name", "モデル名"), ("author", "作者")):
        if m.get(k):
            print(f"{label}: {m[k]}")
    print("--- 履歴 ---")
    for when, what in m["history"]:
        print(f"{when}  {what}")


def load_model():
    import sentencepiece as spm

    if PUBLIC:
        verify(PUBLIC)
        banner(PUBLIC["meta"])
        print(f"作者    : {PUBLIC['meta']['author']}")
        print(f"鍵ID    : {fingerprint(PUBLIC['public_key'])} (署名OK)")
        print("=" * 40)
        sp = spm.SentencePieceProcessor(model_proto=PUBLIC["tok"].numpy().tobytes())
        weights = PUBLIC["model"]
    else:
        sp = spm.SentencePieceProcessor(model_file=TOK)
        c = torch.load(CKPT, map_location="cpu")
        weights = c["model"]
        banner(c.get("meta") or {})
        print("(手元の学習用ファイル・署名なし)")
        print("=" * 40)
    model = Y8arch().to(DEVICE).eval()
    model.load_state_dict(weights)
    return sp, model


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


# ---------- 引き継ぎ ----------
def inherit(model, src):
    s, d = SIZES.get(src), SIZES[SIZE]
    if not s or (s[0], s[2], s[3]) != (d[0], d[2], d[3]) or s[1] >= d[1]:
        sys.exit("引き継げるのは 40m → 50m / 100m、50m → 100m だけだよ")
    if not os.path.exists(ckpt_path(src)):
        sys.exit(f"{ckpt_path(src)} が見つからないよ")
    old = torch.load(ckpt_path(src), map_location="cpu")["model"]
    model.load_state_dict(old, strict=False)
    # 増えた層は出力を0にして、最初は何もしない状態にする
    for blk in model.blocks[s[1]:]:
        nn.init.zeros_(blk.out.weight)
        nn.init.zeros_(blk.down.weight)
    print(f"{src} から引き継いだよ")


# ---------- 学習 ----------
def train():
    if PUBLIC:
        sys.exit("公開用ファイルは学習の続きには使えないよ")
    torch.manual_seed(int(time.time()))
    data = np.memmap(BIN, dtype=np.uint16, mode="r")
    model = Y8arch().to(DEVICE)
    print(f"パラメータ数: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    start, meta = 0, new_meta()
    if os.path.exists(CKPT):
        c = torch.load(CKPT, map_location=DEVICE)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        start = c["step"]
        meta = c.get("meta") or meta
        print(f"{start}ステップから再開")
    elif "--from" in sys.argv:    # 小さいモデルから引き継ぐ(最初の1回だけ)
        src = sys.argv[sys.argv.index("--from") + 1].lower()
        inherit(model, src)
        old = torch.load(ckpt_path(src), map_location="cpu").get("meta")
        if old:
            meta["history"] = list(old["history"])
        add_event(meta, f"{src} から引き継ぎ")

    def batch():
        ix = np.random.randint(0, len(data) - SEQ - 1, BATCH)
        x = torch.from_numpy(np.stack([data[i:i + SEQ + 1].astype(np.int64) for i in ix])).to(DEVICE)
        return x[:, :-1], x[:, 1:]

    def save(step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "meta": meta,
                    "scaler": scaler.state_dict(), "step": step}, CKPT + ".tmp")
        os.replace(CKPT + ".tmp", CKPT)

    step, t0 = start, time.time()
    add_event(meta, f"学習開始 ({start}ステップから)")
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
    add_event(meta, f"学習終了 ({step}ステップ)")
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

    sp, model = load_model()
    sep = sp.piece_to_id("<sep>")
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


STUDIO = f"{DIR}/studio.jsonl"
HELP = """--- スタジオモード ---
/list          会話を番号つきで表示
/del 番号      そのやりとりを消す
/bad 番号      「会話が成立してない」フラグを付ける/外す
/edit 番号 文  Y8archの返事を書き換える
/me 番号 文    自分の発言を書き換える
/save          今の会話をお手本に保存して、次の会話へ
/learn         保存(今の会話も)して、お手本を学習
/studio        スタジオモードを終了"""


def encode_turns(sp, turns):
    """会話をトークン列にする。返事の部分の位置も返す"""
    sep = sp.piece_to_id("<sep>")
    ids, spans = [sp.bos_id()], []
    for turn in turns:
        me, ai = turn[:2]
        ids += sp.encode(me) + [sep]
        start = len(ids)
        ids += sp.encode(ai) + [sep]
        if len(turn) < 3:            # フラグ付きの返事は正解にしない
            spans.append((start, len(ids)))
    return ids, spans


def save_example(turns):
    if turns:
        with open(STUDIO, "a", encoding="utf-8") as f:
            f.write(json.dumps(turns, ensure_ascii=False) + "\n")


def learn(model, sp, encoded=None, steps=100, lr=3e-5, save=True):
    if encoded is None and not os.path.exists(STUDIO):
        print("お手本がまだないよ")
        return
    # 返事ごとに1サンプル。返事の部分だけを正解として学習する
    samples = []
    if encoded is None:
        with open(STUDIO, encoding="utf-8") as f:
            encoded = [encode_turns(sp, json.loads(line)) for line in f]
    for ids, spans in encoded:
        for start, end in spans:
            left = max(0, end - (SEQ + 1))
            x = ids[left:end]
            y = [t if i >= start else -100 for i, t in enumerate(x, left)]
            pad = SEQ + 1 - len(x)
            samples.append((x + [sp.eos_id()] * pad, y + [-100] * pad))
    if not samples:
        print("学習できるお手本がないよ")
        return
    # 元データも半分混ぜて、前に覚えたことを忘れにくくする
    data = np.memmap(BIN, dtype=np.uint16, mode="r")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    model.train()
    for step in range(1, steps + 1):
        picked = [samples[i] for i in np.random.randint(0, len(samples), 8)]
        for i in np.random.randint(0, len(data) - SEQ - 1, 8):
            t = data[i:i + SEQ + 1].astype(np.int64).tolist()
            picked.append((t, t))
        x = torch.tensor([p[0][:-1] for p in picked], device=DEVICE)
        y = torch.tensor([p[1][1:] for p in picked], device=DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 20 == 0:
            print(f"学習中 {step}/{steps}  loss {loss.item():.3f}")
    model.eval()
    if not save:
        return len(samples)
    # 学習前をバックアップしてから、モデルの重みだけ差し替える
    c = torch.load(CKPT, map_location="cpu")
    torch.save(c, CKPT + ".bak")
    c["meta"] = c.get("meta") or new_meta()
    add_event(c["meta"], f"ファインチューニング (お手本の返事{len(samples)}件、{steps}ステップ)")
    c["model"] = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(c, CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
    print(f"学習して保存したよ(学習前は {CKPT}.bak)")


# ---------- 自認 (ID になりきる) ----------
def read_thread(src):
    """スレURL か 保存した .dat を読んで (スレタイ, [(投稿日時とID, 本文)]) を返す"""
    if src.startswith("http"):
        m = re.match(r"https?://([\w-]+\.open2ch\.net)/test/read\.cgi/(\w+)/(\d+)", src)
        if m:
            src = f"https://{m[1]}/{m[2]}/dat/{m[3]}.dat"
        req = urllib.request.Request(src, headers={"User-Agent": "Y8arch"})
        raw = urllib.request.urlopen(req, timeout=30).read()
    else:
        raw = open(src, "rb").read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp932", errors="replace")
    title, posts = "", []
    for line in text.splitlines():
        f = line.split("<>")
        if len(f) < 4:
            continue
        if not posts and len(f) > 4:
            title = f[4].strip()
        body = re.sub(r"<br\s*/?>", " ", f[3], flags=re.I)
        body = html.unescape(re.sub(r"<[^>]+>", "", body))
        body = re.sub(r"h?ttps?://\S+", "", body).strip()
        posts.append((html.unescape(re.sub(r"<[^>]+>", "", f[2])), body))
    return title, posts


def day(text):
    m = re.search(r"(\d{2,4})\D(\d{1,2})\D(\d{1,2})", text)
    return (int(m[1]) % 100, int(m[2]), int(m[3])) if m else None


def encode_chain(sp, chain, reply):
    sep = sp.piece_to_id("<sep>")
    ids = [sp.bos_id()]
    for t in chain:
        ids += sp.encode(t) + [sep]
    start = len(ids)
    ids += sp.encode(reply) + [sep]
    return ids, [(start, len(ids))]


def persona():
    if PUBLIC:
        sys.exit("persona は手元のモデル(20mなど)を指定してね")
    print("スレ(URLか .dat)とIDを交互に入力。スレを空欄にすると次へ")
    sources, uid = [], ""            # (スレ, そのスレでのID)
    while src := input("スレ> ").strip():
        hint = f"(Enterで {uid})" if uid else ""
        new = input(f"ID{hint}> ").strip().removeprefix("ID:")
        while not (new or uid):
            new = input("最初のIDは必要だよ。ID> ").strip().removeprefix("ID:")
        uid = new or uid
        sources.append((src, uid))
    if not sources:
        sys.exit("スレが入力されてないよ")
    date = day(input("日付で絞る(例 2026/12/26、Enterで指定なし)> "))
    found = []                       # (文脈, 本人のレス)
    for src, uid in sources:
        try:
            title, posts = read_thread(src)
        except (OSError, ValueError) as e:
            print(f"読めなかったよ: {src} ({e})")
            continue
        for i, (info_, body) in enumerate(posts):
            m = re.search(r"ID:([^\s<]+)", info_)
            if not m or m[1] != uid or (date and day(info_) != date):
                continue
            anchor = re.search(r">>(\d+)", body)
            k = int(anchor[1]) - 1 if anchor else i - 1
            reply = re.sub(r">>[\d,\-]+", "", body).strip()
            if not reply:
                continue
            chain = [title]
            if i > 0:
                chain.append(posts[0][1])
            if 0 < k < i:
                chain.append(re.sub(r">>[\d,\-]+", "", posts[k][1]).strip())
            found.append((chain, reply))
    print(f"{len(found)}レス見つかったよ")
    if len(found) < 5:
        sys.exit("少なすぎるので中止するね(5レス以上必要)")
    name = input("モデル名(コテハンになる)> ").strip()
    brand = input("ブランド名(任意)> ").strip()
    author = input("あなたの名前> ").strip()
    if not name or not author:
        sys.exit("モデル名と名前は必要だよ")

    sp, model = load_model()
    encoded = [encode_chain(sp, c, r) for c, r in found]
    qa = [["お前誰?", f"ワイは{name}やで"], ["名前は?", f"{name}や"],
          ["コテハンなに?", f"{name}やけど"], ["自己紹介して", f"どうも{name}です"]]
    # 名前の受け答えも混ぜる(レスの3割くらい)
    encoded += [encode_turns(sp, [qa[i % len(qa)]]) for i in range(max(4, len(found) * 3 // 10))]
    learn(model, sp, encoded, steps=300, save=False)

    c = torch.load(CKPT, map_location="cpu")
    meta = c.get("meta") or new_meta()
    meta = {**meta, "id": secrets.token_hex(3), "history": list(meta["history"]),
            "persona": True, "model_name": name, "brand": brand, "author": author}
    # 元にしたIDやスレは、公開ファイルに残さない
    add_event(meta, f"自認を学習 ({len(found)}レス)")
    add_event(meta, f"名前を付けた: {f'{brand} {name}'.strip()}")
    sign_and_save(meta, model.state_dict())
    print("元のモデルはそのままだよ")


def multi():
    """公開用ファイルを何体か入れてスレを回す"""
    global DIM, LAYERS, HEADS, HIDDEN
    import sentencepiece as spm

    if len(sys.argv) < 3 or not all(p.endswith(".pt") for p in sys.argv[2:]):
        sys.exit("使い方: python y8arch.py multi A.pt B.pt ...")
    bots = []
    for path in sys.argv[2:]:
        pack = torch.load(path, map_location="cpu", weights_only=True)
        verify(pack)
        m = pack["meta"]
        banner(m)
        DIM, LAYERS, HEADS, HIDDEN = SIZES[m["size"]]
        model = Y8arch().to(DEVICE).eval()
        model.load_state_dict(pack["model"])
        sp = spm.SentencePieceProcessor(model_proto=pack["tok"].numpy().tobytes())
        bots.append((m.get("model_name") or f"名無し({m['id']})", sp, model))

    title = input("スレタイ> ").strip()
    posts = [input(">>1 の本文> ").strip()]
    v = input("合計レス数(Enterで30)> ").strip()
    n_posts = int(v) if v.isdecimal() else 30
    authors = [None]
    print(f"\n【{title}】\n1 名無し: {posts[0]}")
    for n in range(2, n_posts + 1):
        k = 1 if n == 2 or random.random() < 0.35 else random.randint(max(2, n - 4), n - 1)
        choices = [i for i in range(len(bots)) if i != authors[k - 1]] or [0]
        who = random.choice(choices)
        name, sp, model = bots[who]
        chain = [title, posts[0]] + ([posts[k - 1]] if k > 1 else [])
        history = [sp.bos_id()]
        for t in chain:
            history += sp.encode(t) + [sp.piece_to_id("<sep>")]
        for _ in range(3):
            text = sp.decode(generate(model, sp, history))
            if text not in posts:
                break
        posts.append(text)
        authors.append(who)
        print(f"{n} {name}\n  >>{k} {text}")


def chat():
    sp, model = load_model()
    turns, studio = [], False
    print(f"Y8arch {SIZE}起動 (/studio でスタジオモード、reset でリセット、exit で終了)")
    while True:
        msg = input("[スタジオ] あなた> " if studio else "あなた> ").strip()
        if msg == "exit":
            break
        if msg == "reset":
            turns = []
        elif msg == "/studio":
            studio = not studio
            print(HELP if studio else "通常モードに戻ったよ")
        elif msg.startswith("/"):
            if not studio:
                print("先に /studio と打ってね")
                continue
            cmd, *args = msg.split(maxsplit=2)
            n = int(args[0]) - 1 if args and args[0].isdecimal() else -1
            ok = 0 <= n < len(turns)
            if cmd == "/del" and ok:
                del turns[n]
            elif cmd in ("/edit", "/me") and ok and len(args) == 2:
                turns[n][1 if cmd == "/edit" else 0] = args[1]
                del turns[n][2:]      # 直したらフラグは外す
            elif cmd == "/bad" and ok:
                if len(turns[n]) > 2:
                    del turns[n][2:]
                else:
                    turns[n].append("bad")
            elif cmd in ("/save", "/learn"):
                save_example(turns)
                turns = []
                if cmd == "/learn" and PUBLIC:
                    print("公開用ファイルは学習できないよ(お手本の保存だけしました)")
                elif cmd == "/learn":
                    learn(model, sp)
                else:
                    print("保存したよ")
                continue
            elif cmd != "/list":
                print(HELP)
                continue
            for i, turn in enumerate(turns, 1):
                mark = "  [不成立]" if len(turn) > 2 else ""
                print(f"{i}. あなた> {turn[0]}\n   Y8arch> {turn[1]}{mark}")
        elif msg:
            history = encode_turns(sp, turns)[0] + sp.encode(msg) + [sp.piece_to_id("<sep>")]
            ai = sp.decode(generate(model, sp, history))
            turns.append([msg, ai])
            print(f"Y8arch> {ai}")


if __name__ == "__main__":
    cmd = {"prepare": prepare, "train": train, "chat": chat, "thread": thread,
           "export": export, "info": info,
           "persona": persona, "multi": multi}.get(sys.argv[1] if len(sys.argv) > 1 else "")
    cmd() if cmd else print(__doc__)
