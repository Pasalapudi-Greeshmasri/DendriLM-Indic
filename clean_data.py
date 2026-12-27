"""Filter noisy pairs: data/{bho,hin}.{train,dev} -> data/{bho,hin}.clean.{train,dev}.

Keeps a pair only if the source has a distinctly Bhojpuri word and the two
sides share enough words. This is a rough heuristic: it also drops some good pairs.
"""
from pathlib import Path

MARKERS = set(
    "बा बाटे बाटी बाड़े बाड़ें बाड़न बाड़ू बानी बानीं बिया बावे नइखे नईखे "
    "भइल भईल गइल गईल कइल कईल रहल देहल दिहल लिहल लेहल होखे होखी होला जाला "
    "रउआ रउवा रउरा हमनी तोहार हमार ओकर एकर ओकरा एकरा काहे कइसे इहे उहे".split()
)
PUNCT = str.maketrans({c: " " for c in ".,!?;:\"'()[]{}-–—।॥…“”‘’|"})
MIN_OVERLAP = 0.2


def words(sentence):
    return set(sentence.translate(PUNCT).split())


def keep(src, tgt):
    s, t = words(src), words(tgt)
    if not s or not t or not s & MARKERS:
        return False
    return len(s & t) / min(len(s), len(t)) >= MIN_OVERLAP


def main():
    data = Path(__file__).parent / "data"
    for split in ("train", "dev"):
        src = (data / f"bho.{split}").read_text(encoding="utf-8").split("\n")
        tgt = (data / f"hin.{split}").read_text(encoding="utf-8").split("\n")
        pairs = [(s, t) for s, t in zip(src, tgt) if keep(s, t)]
        for lang, i in (("bho", 0), ("hin", 1)):
            text = "".join(p[i] + "\n" for p in pairs)
            (data / f"{lang}.clean.{split}").write_text(text, encoding="utf-8", newline="\n")
        print(f"{split}: kept {len(pairs)} of {len([s for s in src if s])}")
        if split == "train":
            sample = "".join(f"BHO: {s}\nHIN: {t}\n\n" for s, t in pairs[:10])
            (data / "sample_clean.txt").write_text(sample, encoding="utf-8")


if __name__ == "__main__":
    main()
