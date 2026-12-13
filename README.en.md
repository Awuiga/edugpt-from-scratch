# EduGPT from Scratch

[Русский](README.md) · **English**

A decoder-only Transformer built from scratch in PyTorch to continue English educational text. The project includes byte-level BPE, two causal attention implementations, and Weight Tying between the token embedding and the output projection.

## My experiments

I wrote the [seven source files](src/). In [benchmark.py](src/benchmark.py), I compare logits and timings for manual attention and SDPA, check that the embedding and output layers share a weight object, and count parameters with and without weight tying. Sharing the matrix reduced the parameter count by **23.30%**.

## Additional run with Codex

Following my experimental design, Codex ran the benchmark and training on an **RTX 2070**, verified the saved weights and compared 48 generations. The SDPA model with weight tying completed **10,000 steps in 292.96 s** and reached **370.49 test perplexity**. The [report in Russian](reports/report.md) describes the measurements and additional checks.

## Architecture

```mermaid
flowchart TD
    A["Token IDs · up to 256 positions"] --> B["Token and position embeddings · 256"]
    B --> C["6 Transformer blocks · 8 heads each"]
    C --> D["LayerNorm and output projection"]
    D --> E["Next-token logits · 8,192 entries"]
    B -. "Shared token weight matrix" .-> D
```

Each block has two pre-normalized residual branches, causal self-attention and a GELU MLP with a 1,024-wide hidden layer. Manual attention explicitly computes scores, applies a causal mask, and evaluates softmax. SDPA calls `scaled_dot_product_attention` with `is_causal=True`.

### Weight Tying

`token_embedding.weight` and `lm_head.weight` reference the same `nn.Parameter` of shape `[8192, 256]`. It occurs once in AdamW's parameter list. The output bias remains separate.

| Configuration | Trainable parameters |
|---|---:|
| Untied | 9,002,496 |
| Weight Tying | 6,905,344 |
| Reduction | **2,097,152 (23.30%)** |

This comparison measures parameter savings. The full training run used the tied configuration.

[![Trainable parameter comparison](reports/weight_tying.png)](reports/weight_tying.png)

## Data and training

`src/data.py` streams FineWeb-Edu with the `sample-10BT` configuration, seed 42, and a 10,000-document shuffle buffer. It assigns up to 30,000 documents to training and 1,000 each to validation and test. Byte-level BPE learns from the training split. An `[EOS]` marker follows each encoded document. The token stream is divided into non-overlapping 256-token windows with targets shifted by one. [FineWeb-Edu dataset card and licensing](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

The experiment reused the saved token tensors.

| Split | Tokens | Complete windows |
|---|---|---|
| train | 37,394,414 | 146,071 |
| val | 500,000 | 1,953 |
| test | 500,000 | 1,953 |

| Setting | Value |
|---|---:|
| Seed | 42 |
| Batch size | 16 |
| Training steps | 10,000 |
| Optimizer | AdamW |
| Peak learning rate | 0.0003 |
| Warmup | 500 steps |
| Learning rate after cosine decay | 0.00003 |
| Gradient norm limit | 1.0 |
| CUDA precision | FP16 autocast with GradScaler |

## Results of the Codex run

| Metric | SDPA with Weight Tying |
|---|---|
| AdamW updates | 9,998 |
| Training loss at step 10 | 169.351639 |
| Training loss at step 10,000 | 5.917431 |
| Validation loss | 5.972328 |
| Test loss | 5.914830 |
| Test perplexity | 370.4913 |
| Full training command wall time | 292.96 s |

Wall time includes startup, data loading, training, validation, and saving. Validation and test losses are token-weighted means across all complete windows. Test perplexity is `exp(test_loss)`. [Full test report](reports/report.md) · [Exact metrics](reports/metrics.json)

### Training curves

Training loss was logged every 10 steps. The faint curve shows individual batch losses and the emphasized curve shows a centered 31-point moving average. The loss axis is logarithmic.

[![Training loss and moving average](reports/training_loss.png)](reports/training_loss.png)

[![Learning rate schedule](reports/learning_rate.png)](reports/learning_rate.png)

[Training history CSV](reports/training_history.csv)

### My manual attention and SDPA benchmark

Both attention paths use identical weights, Weight Tying, and inputs of shape `[16, 256]`. On the RTX 2070, timings average 50 forward calls and 20 training steps per variant after 10 warmup iterations, using FP16 autocast.

| Measurement | Manual Attention | SDPA | Speedup |
|---|---|---|---|
| Forward pass | 14.606 ms | 6.650 ms | 2.20× |
| Training step | 46.335 ms | 26.887 ms | 1.72× |

The maximum absolute FP32 logit difference was **7.63 × 10⁻⁵**. [Equivalence checks and benchmark protocol](reports/report.md)

[![Forward pass latency](reports/forward.png)](reports/forward.png)

[![Training step latency](reports/training_step.png)](reports/training_step.png)

### Additional generation study

Four fixed educational prompts were tested at temperatures `0.3`, `0.7`, `1.0`, and `1.3` and top-k values `10`, `40`, and `100`. All 48 samples reset seed 42 and use a 200-token cap.

At temperature 0.3 and top-k 10, continuations looped on phrases such as “the same time”. At 1.3/100, none repeated word trigrams, but fragmented and invented words still dominated. None of the 48 continuations gave a coherent on-topic explanation.

The default script produced the following text with `temperature=0.7` and `top_k=40`.

> Machine learning is a branch of the use of the first, and the same time, the other-p.
> The a person is the two-and gatreal of the PD-h.
> The “A” and the the.
> The A. It is a very much as the dress of the people of a pesties. The people of the, or, a few years and the following the the same time that the first two.
> Stand the that the most of the same time. If you are the Passe, the they are many of the same in the first in the some of the their.
> The S.
> The most people have been by the same time of the Sod, the the
> The […]

[Generation comparison](reports/generation_comparison.md) · [All 48 outputs and ratings](reports/generation.json)

### Limitations

The model was trained for next-token prediction. Generated explanations can drift off topic, repeat phrases, or contain factual errors. The experiment covers one trained checkpoint, four prompts, and one generation seed.

## Run on Windows

Verified with Python 3.13.2 and PyTorch 2.14.1+cu126 on the RTX 2070. GPU training requires a CUDA-enabled PyTorch build. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```powershell
git clone https://github.com/Awuiga/edugpt-from-scratch.git
Set-Location edugpt-from-scratch
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src/data.py
python src/benchmark.py
python src/train.py
python src/evaluate.py
python src/generate.py
```

`data.py` writes the tokenizer and tensors to `data/`. Reuse them if they are available. `train.py` saves `data/checkpoint.pt` and resumes from that file when it exists. For a fresh run, choose a new checkpoint path or preserve the previous checkpoint elsewhere. `config.yaml` contains `use_sdpa`, `tie_weights`, and the sampling settings. Evaluation and generation should use the configuration that matches their checkpoint.

`benchmark.py` uses random inputs and runs without a dataset. Keep `tie_weights: true` for the parameter comparison. Each call to `generate.py` produces one continuation. The results of the separate 48-sample study are in `reports/`.
