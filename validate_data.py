import argparse
from pathlib import Path

def read_lines(path):
    return Path(path).read_text(encoding="utf-8").splitlines()

def main():
    p = argparse.ArgumentParser(description="Check line-aligned parallel translation files.")
    p.add_argument("--src", required=True)
    p.add_argument("--tgt", required=True)
    p.add_argument("--show", type=int, default=3)
    a = p.parse_args()
    src, tgt = read_lines(a.src), read_lines(a.tgt)
    print(f"Source lines: {len(src)}")
    print(f"Target lines: {len(tgt)}")
    if len(src) != len(tgt):
        raise SystemExit("ERROR: files are not line-aligned; each source line must match the target line at the same index.")
    empty = [i + 1 for i, (s, t) in enumerate(zip(src, tgt)) if not s.strip() or not t.strip()]
    print("Empty aligned rows:", len(empty))
    if empty[:10]:
        print("First empty row numbers:", empty[:10])
    print("\nSample pairs:")
    for i, (s, t) in enumerate(zip(src[:a.show], tgt[:a.show]), 1):
        print(f"{i}. SRC: {s}\n   TGT: {t}")
    print("\nBasic validation passed. This does not verify translation correctness, licensing, or train/test leakage.")

if __name__ == "__main__":
    main()
