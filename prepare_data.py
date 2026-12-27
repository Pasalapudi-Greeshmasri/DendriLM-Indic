"""Make data/bho.train, hin.train, bho.dev, hin.dev from NLLB mined Bhojpuri-Hindi pairs.

The mined data is automatically aligned and can be noisy, so read a few pairs
before training. Keep FLORES+ for testing only.
"""
import gzip
import io
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/allennlp-data-bucket/nllb/bho_Deva-hin_Deva.gz"
TRAIN_SIZE = 20000
DEV_SIZE = 500


def collect(lines, needed):
    """Return up to `needed` cleaned, unique (Bhojpuri, Hindi) pairs."""
    pairs, seen_src, seen_tgt = [], set(), set()
    for line in lines:
        cols = line.rstrip("\r\n").split("\t")
        if len(cols) < 2:
            continue
        src, tgt = " ".join(cols[0].split()), " ".join(cols[1].split())
        n_src, n_tgt = len(src.split()), len(tgt.split())
        if not (3 <= n_src <= 80 and 3 <= n_tgt <= 80):
            continue
        if src == tgt or max(n_src, n_tgt) > 2 * min(n_src, n_tgt):
            continue
        if src in seen_src or tgt in seen_tgt:
            continue
        seen_src.add(src)
        seen_tgt.add(tgt)
        pairs.append((src, tgt))
        if len(pairs) == needed:
            break
    return pairs


def write(path, sentences):
    path.write_text("\n".join(sentences) + "\n", encoding="utf-8", newline="\n")


def main():
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)

    print("Downloading (only as much as needed)...")
    with urllib.request.urlopen(URL, timeout=60) as response:
        with gzip.GzipFile(fileobj=response) as unzipped:
            text = io.TextIOWrapper(unzipped, encoding="utf-8", errors="replace")
            pairs = collect(text, TRAIN_SIZE + DEV_SIZE)

    if len(pairs) <= DEV_SIZE:
        raise SystemExit(f"Only {len(pairs)} usable pairs found; nothing written.")

    dev, train = pairs[:DEV_SIZE], pairs[DEV_SIZE:]
    for name, part in (("train", train), ("dev", dev)):
        write(out / f"bho.{name}", [s for s, _ in part])
        write(out / f"hin.{name}", [t for _, t in part])

    print(f"Done: {len(train)} train pairs, {len(dev)} dev pairs")
    # Console may not show Devanagari well, so the samples go to a file.
    write(out / "sample.txt", [f"BHO: {s}\nHIN: {t}\n" for s, t in train[:5]])
    print("Open data/sample.txt in VS Code to check 5 pairs.")


if __name__ == "__main__":
    main()
