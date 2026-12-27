"""LoRA fine-tuning with standard, dendritic or random-sparse FFN variants."""
import argparse, random
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import LoraConfig, get_peft_model
import dffn
from device_utils import choose_device, report_device

def lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--src_lang", default="bho_Deva")
    ap.add_argument("--tgt_lang", default="hin_Deva")
    ap.add_argument("--train_src", required=True)
    ap.add_argument("--train_tgt", required=True)
    ap.add_argument("--ffn", default="standard", choices=["standard", "dendritic", "random_sparse"])
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    a = ap.parse_args()
    if a.grad_accum < 1:
        ap.error("--grad_accum must be >= 1")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = choose_device(a.device)
    report_device(device)

    src, tgt = lines(a.train_src), lines(a.train_tgt)
    if len(src) != len(tgt) or not src:
        raise ValueError("Training files must be non-empty and have equal line counts.")
    tok = AutoTokenizer.from_pretrained(a.base, src_lang=a.src_lang, tgt_lang=a.tgt_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base)

    if a.ffn != "standard":
        n = dffn.convert(model, a.ffn, a.K, a.keep, seed=a.seed * 1000)
        print(f"Converted {n} FFNs; effective masked fc1 parameters: {dffn.effective_params(model):,}")

    cfg = LoraConfig(r=a.lora_r, lora_alpha=2*a.lora_r, lora_dropout=0.05,
                     target_modules=["q_proj", "v_proj"], task_type="SEQ_2_SEQ_LM")
    model = get_peft_model(model, cfg)
    for name, param in model.named_parameters():
        if ".fc1." in name:
            param.requires_grad = True
    model.to(device).train()
    model.print_trainable_parameters()

    data = list(zip(src, tgt))
    def collate(batch):
        s, t = zip(*batch)
        enc = tok(list(s), text_target=list(t), return_tensors="pt",
                  padding=True, truncation=True, max_length=128)
        enc["labels"][enc["labels"] == tok.pad_token_id] = -100
        return enc

    dl = DataLoader(data, batch_size=a.bs, shuffle=True, collate_fn=collate)
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    updates_per_epoch = (len(dl) + a.grad_accum - 1) // a.grad_accum
    total_steps = max(1, a.epochs * updates_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min(1.0, (step + 1) / 100) * max(0.0, 1 - step / total_steps)
    )
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    step = 0
    opt.zero_grad(set_to_none=True)

    for epoch in range(a.epochs):
        for batch_idx, batch in enumerate(dl):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss / a.grad_accum
            scaler.scale(loss).backward()
            should_step = ((batch_idx + 1) % a.grad_accum == 0) or ((batch_idx + 1) == len(dl))
            if should_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step % 10 == 0:
                    print(f"epoch {epoch+1}/{a.epochs} step {step}/{total_steps} loss {loss.item()*a.grad_accum:.4f}")

    model = model.merge_and_unload()
    dffn.bake_all(model)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print("Saved model to", a.out)

if __name__ == "__main__":
    main()
