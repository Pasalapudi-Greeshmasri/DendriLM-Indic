# DendriLM-Indic

**Input-Restricted Dendritic FFN Adaptation for Low-Resource Translation**

A controlled study of Bhojpuri → Hindi machine translation, testing whether a dendritic feed-forward adaptation helps a pretrained multilingual model on a low-resource language.

## Research question

Can an input-restricted dendritic FFN adapt NLLB-200 to a low-resource language better than an equal-density random-sparse control, standard LoRA, or no adaptation?

## Setup

- **Base model:** NLLB-200-distilled-600M
- **Language pair:** Bhojpuri → Hindi
- **Training data:** 2,435 filtered, mined parallel sentence pairs
- **Evaluation:** FLORES+ devtest (1,012 sentences), BLEU and chrF++
- **Systems compared:**
  1. Unadapted base model
  2. Standard LoRA
  3. Dendritic FFN (warm-started)
  4. Random-sparse FFN (equal-density control)

## Results (single seed)

| System | BLEU | chrF++ |
|---|---|---|
| Base NLLB-600M | 21.29 | 45.69 |
| Standard LoRA | 18.76 | 42.27 |
| Dendritic FFN | 13.37 | 36.26 |
| Random-sparse control | 13.92 | 36.90 |

In these initial single-seed runs, dendritic adaptation did **not** outperform the random-sparse control, standard LoRA or the unadapted model.

> **Status:** multi-seed experiments are in progress. These numbers will be updated with the mean and standard deviation across seeds.

## Repository structure

```
dendri/                package with the dendritic modules
dffn.py                dendritic FFN module (DendriticFC1)
sae.py                 SAE script (add one line on what it does)
quant.py               optional quantization (needs CUDA and bitsandbytes)
train.py               fine-tuning script
eval_baselines.py      evaluation on FLORES+ (BLEU, chrF++)
prepare_data.py        builds the training pairs
clean_data.py          cleans the mined data
validate_data.py       checks line counts and empty rows
device_utils.py        automatic CPU / CUDA selection
check_environment.py   environment check
requirements.txt       core dependencies
requirements-quant.txt optional quantization dependencies
```

## Run locally

Requires Python 3.10 or 3.11.

**1. Set up the environment**

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python check_environment.py
```

**2. Smoke test the dendritic FFN module** (does not train NLLB)

```bash
python -c "import torch; from torch import nn; from dffn import DendriticFC1; m=DendriticFC1(nn.Linear(16,32),K=4,keep=0.5,mode='dendritic'); y=m(torch.randn(2,5,16)); print('shape:',tuple(y.shape)); print('effective masked weights:',int(m.mask.sum()))"
```

The output should include shape `(2, 5, 32)`.

**3. Prepare and validate data**

The data is not included in this repository. Put your aligned files under `data/`:

```
data/bho.train   data/hin.train   (training pairs)
data/bho.test    data/hin.test    (evaluation set)
```

Then check them:

```bash
python validate_data.py --src data/bho.train --tgt data/hin.train
```

The validator checks line counts and empty rows only. It does not check translation quality, licensing or train/test leakage.

**4. Train**

Fine-tuning NLLB-200-distilled-600M is slow on a laptop CPU and may run out of memory. A CUDA GPU (for example on Colab or Kaggle) is recommended.

```bash
python train.py --ffn dendritic --seed 1 \
  --train_src data/bho.train --train_tgt data/hin.train \
  --out runs/dendritic_s1 --device auto --bs 1 --grad_accum 8 --epochs 1
```

Use `--device cuda` only on a compatible NVIDIA GPU. AMD GPUs need a separately verified ROCm setup.

**5. Evaluate**

```bash
python eval_baselines.py --model facebook/nllb-200-distilled-600M \
  --src_file data/bho.test --tgt_file data/hin.test \
  --out results/baseline.json --device auto --quant none
```

## Limitations

- Results above are single-seed. Multi-seed experiments are in progress.
- Confirm the NLLB language codes and tokenizer behaviour before running new experiments.
- bitsandbytes quantization is optional and CUDA-dependent, so it is not in the core requirements.

## Notes

Negative results are reported on purpose. The goal is a controlled comparison with fair baselines, not a headline number.

## Author

Greeshma Sri Pasalapudi, B.Tech CSE (AI & ML), Sir C. R. Reddy College of Engineering, Eluru.

- LinkedIn: [Greeshma Sri Pasalapudi](https://www.linkedin.com/in/pasalapudi-greeshmasri)
- GitHub: [Pasalapudi-Greeshmasri](https://github.com/Pasalapudi-Greeshmasri)

