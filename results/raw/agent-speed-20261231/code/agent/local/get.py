"""下载模型权重，核对 sha256。断了再跑一遍，接着下。只用标准库。

  nice -n 19 ionice -c3 python get.py /var/tmp/models

先从 ModelScope 下，不通再换 hf-mirror。两边放的是同一份文件，大小和 sha256 都一样。"""
import hashlib, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO, SUB = "unsloth/Qwen4-35B-A3B-GGUF", "UD-Q6_K"
FILES = {  # 文件名: (字节数, sha256)。取自模型库，提交 e1bd2361e113
    "Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf": (29_186_981_984, "803fa804febe849e9a649f688b158fd1aeaf2a47e4a2a73379987f08e8948745"),  # 主体，进显存
    "Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf": (21_760_487_616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),  # n-gram 表，留在主内存
}
FROM = (f"https://www.modelscope.cn/models/{REPO}/resolve/master/{SUB}/", f"https://hf-mirror.com/{REPO}/resolve/main/{SUB}/")
PIECE, LINES = 64 << 20, 8  # 一段多大，同时下几段


def piece(fd, name, at, size):
    """下一段，写到它该在的位置。每段换着源试，最多 8 次"""
    end = min(at + PIECE, size)
    for k in range(8):
        try:
            q = urllib.request.Request(FROM[k // 2 % len(FROM)] + name, headers={"Range": f"bytes={at}-{end - 1}", "User-Agent": "Wget/1.21"})
            with urllib.request.urlopen(q, timeout=60) as r:
                if r.status != 206: raise OSError(f"不支持分段（{r.status}）")
                p = at
                while b := r.read(1 << 20): os.pwrite(fd, b, p); p += len(b)
            if p == end: return at
            raise OSError("没下全")
        except OSError as e: last = e; time.sleep(1 + k)
    raise SystemExit(f"{name} 第 {at} 字节起下不动：{last}")


def fetch(folder, name, size):
    path, note = os.path.join(folder, name), os.path.join(folder, name + ".parts")
    if os.path.exists(path) and not os.path.exists(note): return path
    have = set(json.load(open(note))) if os.path.exists(note) and os.path.exists(path) else set()
    todo, t, fd = [x for x in range(0, size, PIECE) if x not in have], time.time(), os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    json.dump(sorted(have), open(note, "w")); os.ftruncate(fd, size)
    with ThreadPoolExecutor(LINES) as pool:
        for n, at in enumerate(pool.map(lambda x: piece(fd, name, x, size), todo), 1):
            have.add(at); json.dump(sorted(have), open(note, "w"))
            if n % 40 == 0 or n == len(todo): print(f"{name} {len(have) * PIECE / size:.0%}，{n * PIECE / 1e6 / (time.time() - t):.0f} MB/秒", flush=True)
    os.close(fd); os.remove(note); return path


def main(folder):
    os.makedirs(folder, exist_ok=True)
    for name, (size, want) in FILES.items():
        t = time.time(); path = fetch(folder, name, size); mid = time.time()
        if os.path.exists(path + ".ok"): print(name, "核对过了"); continue
        with open(path, "rb") as f: got = hashlib.file_digest(f, "sha256").hexdigest()
        if os.path.getsize(path) != size or got != want: os.remove(path); raise SystemExit(f"{name} 的 sha256 不对，删掉了。再跑一遍重下：{got}")
        open(path + ".ok", "w").close(); print(f"{name}：下载 {mid - t:.0f} 秒，核对 {time.time() - mid:.0f} 秒，sha256 对", flush=True)


if __name__ == "__main__": main(sys.argv[1])
