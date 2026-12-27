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

Code and notebooks will be added here as the experiments are cleaned up.

## Notes

Negative results are reported on purpose. The goal is a controlled comparison with fair baselines, not a headline number.

## Author

Greeshma Sri Pasalapudi, B.Tech CSE (AI & ML), Sir C. R. Reddy College of Engineering, Eluru.

- LinkedIn: [Greeshma Sri Pasalapudi](https://www.linkedin.com/in/pasalapudi-greeshmasri)
- GitHub: [Pasalapudi-Greeshmasri](https://github.com/Pasalapudi-Greeshmasri)

