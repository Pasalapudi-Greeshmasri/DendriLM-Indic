"""SAE probes on encoder residual stream + Bhojpuri-specificity candidates for human annotation.

Bhojpuri sentences and their Hindi translations are passed through the encoder (each with its own
src_lang tag). An SAE is trained per layer on pooled activations. Features are ranked by how much
more often they fire on Bhojpuri than on the parallel Hindi text. Top-20 per layer are exported
with example tokens for two native-speaker annotators (BSS = share rated Bhojpuri-specific).
Dims and layer indices are read from the model config.
"""
import argparse, csv, os
from device_utils import choose_device, report_device
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


def lines(p):
    return [l.rstrip("\n") for l in open(p, encoding="utf-8")]


class SAE(nn.Module):
    def __init__(self, d, expand=8):
        super().__init__()
        self.enc = nn.Linear(d, d * expand)
        self.dec = nn.Linear(d * expand, d, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d))
        self.normalize()

    @torch.no_grad()
    def normalize(self):
        self.dec.weight.div_(self.dec.weight.norm(dim=0, keepdim=True) + 1e-8)

    def encode(self, x):
        return F.relu(self.enc(x - self.b_dec))

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z) + self.b_dec, z


@torch.no_grad()
def collect(model, tok, sents, lang, layers, device, bs=32):
    tok.src_lang = lang
    store = {l: [] for l in layers}
    meta = []  # (sentence_idx, token_string)
    cur = {}
    hooks = [model.model.encoder.layers[l].register_forward_hook(
        lambda m, i, o, l=l: cur.__setitem__(l, (o[0] if isinstance(o, tuple) else o).float()))
        for l in layers]
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        model.model.encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        keep = enc["attention_mask"].bool()
        for l in layers:
            store[l].append(cur[l][keep].cpu())
        for j in range(enc["input_ids"].shape[0]):
            ids = enc["input_ids"][j][keep[j]].tolist()
            meta += [(i + j, t) for t in tok.convert_ids_to_tokens(ids)]
    for h in hooks:
        h.remove()
    return {l: torch.cat(v) for l, v in store.items()}, meta


def train_sae(x, expand, l1, device, epochs=20, bs=4096, lr=3e-4):
    scale = (x.shape[1] ** 0.5) / x.norm(dim=1).mean()
    x = (x * scale).to(device)
    sae = SAE(x.shape[1], expand).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    for ep in range(epochs):
        perm = torch.randperm(x.shape[0], device=device)
        for i in range(0, len(perm), bs):
            b = x[perm[i:i + bs]]
            xh, z = sae(b)
            loss = F.mse_loss(xh, b) + l1 * z.abs().sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sae.normalize()
    with torch.no_grad():
        xh, z = sae(x[:20000])
        stats = dict(mse=F.mse_loss(xh, x[:20000]).item(), l0=(z > 0).float().sum(-1).mean().item(),
                     dead_frac=((sae.encode(x[:50000]) > 0).sum(0) == 0).float().mean().item())
    return sae, scale, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--src_file", required=True, help="Bhojpuri sentences")
    ap.add_argument("--tgt_file", required=True, help="parallel Hindi sentences")
    ap.add_argument("--src_lang", default="bho_Deva")
    ap.add_argument("--tgt_lang", default="hin_Deva")
    ap.add_argument("--expand", type=int, default=8)
    ap.add_argument("--l1", type=float, default=5e-3, help="tune so mean L0 is roughly 20-100")
    ap.add_argument("--min_freq", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    device = choose_device(a.device)
    report_device(device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(device).eval()
    n = model.config.encoder_layers
    layers = [n // 4, n // 2, n - 1]
    bho, hin = lines(a.src_file), lines(a.tgt_file)
    Xb, mb = collect(model, tok, bho, a.src_lang, layers, device)
    Xh, _ = collect(model, tok, hin, a.tgt_lang, layers, device)

    for l in layers:
        sae, scale, st = train_sae(torch.cat([Xb[l], Xh[l]]), a.expand, a.l1, device)
        print(f"layer {l}: {st}")
        with torch.no_grad():
            zb = torch.cat([sae.encode((Xb[l][i:i + 8192] * scale).to(device)) for i in range(0, len(Xb[l]), 8192)])
            zh = torch.cat([sae.encode((Xh[l][i:i + 8192] * scale).to(device)) for i in range(0, len(Xh[l]), 8192)])
            fb, fh = (zb > 0).float().mean(0), (zh > 0).float().mean(0)
            spec = (fb - fh) / (fb + fh + 1e-8)
            spec[fb < a.min_freq] = -2
            top = spec.topk(20).indices.tolist()
        with open(f"{a.out}/layer{l}_candidates.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["feature", "freq_bho", "freq_hin", "specificity", "top_tokens_with_sent_idx", "annotator1", "annotator2"])
            for k in top:
                idx = zb[:, k].topk(5).indices.tolist()
                ex = "; ".join(f"{mb[i][1]}@{mb[i][0]}" for i in idx)
                w.writerow([k, f"{fb[k]:.4f}", f"{fh[k]:.4f}", f"{spec[k]:.3f}", ex, "", ""])
        torch.save({"sae": sae.state_dict(), "scale": scale, "stats": st}, f"{a.out}/sae_layer{l}.pt")
    print("Done. Give the CSVs to two native annotators; compute BSS and Cohen's kappa from their columns.")


if __name__ == "__main__":
    main()
