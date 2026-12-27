"""Evaluate a seq2seq MT model: BLEU, chrF++, tokens/sec, peak GPU memory, model size."""
import argparse, json, time, os
import torch, sacrebleu
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from quant import size_gb
from device_utils import choose_device, report_device


def lines(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src_lang", default="bho_Deva")
    ap.add_argument("--tgt_lang", default="hin_Deva")
    ap.add_argument("--src_file", required=True)
    ap.add_argument("--tgt_file", required=True)
    ap.add_argument("--quant", default="none", choices=["none", "int8", "nf4", "hybrid"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()

    device = choose_device(a.device)
    report_device(device)
    tok = AutoTokenizer.from_pretrained(a.model, src_lang=a.src_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    if a.quant != "none":
        if device.type != "cuda":
            raise RuntimeError("bitsandbytes quantization in this project requires a supported CUDA GPU. Use --quant none on CPU.")
        from quant import apply_quant
        model = apply_quant(model, a.quant)
    else:
        model = model.to(device)
    src, ref = lines(a.src_file), lines(a.tgt_file)
    assert len(src) == len(ref), "source/reference length mismatch"
    tgt_id = tok.convert_tokens_to_ids(a.tgt_lang)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    hyps, n_tok, t0 = [], 0, time.time()
    for i in range(0, len(src), a.batch):
        enc = tok(src[i:i + a.batch], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out = model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=a.beams,
                                 max_new_tokens=256)
        n_tok += int((out != tok.pad_token_id).sum())
        hyps += tok.batch_decode(out, skip_special_tokens=True)
    dt = time.time() - t0

    bleu = sacrebleu.corpus_bleu(hyps, [ref])
    chrf = sacrebleu.corpus_chrf(hyps, [ref], word_order=2)  # chrF++
    res = dict(model=a.model, quant=a.quant, bleu=bleu.score, bleu_sig=str(bleu.format(signature=True)),
               chrfpp=chrf.score, size_gb=size_gb(model), peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None),
               tokens_per_sec=n_tok / dt, device=str(device), n=len(src))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=2)
    with open(a.out.replace(".json", ".hyp.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(hyps))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
