# CSED342 HW8 — Implementing a GPT Language Model

**POSTECH | CSED342 Artificial Intelligence | Fall 2026**  
**Instructor:** Prof. Hwanjo Yu  
**Contact:** Seokho Youn ([kai0920@postech.ac.kr](mailto:kai0920@postech.ac.kr))  
**Assignment:** [assign8.pdf](assign8.pdf)  
**Important:** Please note that the assignment deadline is December 26, 2026.  
**Deadline:** December 26, 2026, 23:59 KST  
**Submission:** Your public GitHub repository URL **and** final report PDF on PLMS.

Implement a small GPT language model based on a decoder-only Transformer. Problems 1 and 2 are worth 100 points in total. Problem 3 is optional and offers up to 20 additional points.

## Results

The baseline used seed 2026. The lowest validation loss occurred at step 5,000.

| Model | Validation PPL ↓ | Test PPL ↓ | Parameters |
| :--- | ---: | ---: | ---: |
| Baseline (Problem 2) | 8.1753 | 8.0282 | 4,902,400 |

**Report:** [Final report PDF](report/final_report.pdf).

**Best checkpoint:** [best.pt](runs/baseline/best.pt)

### PPL (Perplexity)

Perplexity (PPL) is a common evaluation metric for language models, including LLMs. At each position, the model predicts a probability distribution over the next token. We use the probability of the actual next token to evaluate the prediction. A token may represent a byte or a sequence of bytes under the provided BPE tokenizer.

Let $N$ be the number of evaluated tokens and $p_i$ the probability assigned to the correct next token at position $i$, given the preceding tokens in the evaluation text.

$$
\mathcal{L}_{\mathrm{CE}}=-\frac{1}{N}\sum_{i=1}^{N}\log p_i,\qquad
\mathrm{PPL}=e^{\mathcal{L}_{\mathrm{CE}}}
$$

If every correct token receives probability 0.5, PPL is 2; if each receives 0.25, PPL is 4. **Lower PPL is better** on the same dataset and tokenizer. The evaluation script calculates PPL automatically.

## Grading

| Component | Points |
| :--- | ---: |
| Problem 1: Understanding Transformer | 30 |
| Problem 2 Part A: Model implementation | 50 |
| Problem 2 Part B: Training and evaluation | 20 |
| **Total (required)** | **100** |
| Problem 3: Further improvements (optional) | +20 |
| **Maximum including optional work** | **120** |

Problem 3 is optional and assessed qualitatively for up to 20 additional points, as described in Section 4.

## 1. Setup

Clone the public submission repository.

```bash
git clone https://github.com/hyeinkim0214/CSED342-HW8-20250274.git
cd CSED342-HW8-20250274
```

Run the remaining commands from your repository root. The prepared TinyStories files and tokenizer are supplied in `data/tinystories_bpe/`. No separate download or preprocessing is needed. Do not change the data or tokenizer.

```bash
conda create -n hw8 python=3.12 -y
conda activate hw8
python -m pip install -r requirements.txt
```

For the CSE cluster, use `python -m pip install -r requirements-cluster.txt` instead. This specifies the CUDA 11.8 environment. Request a GPU through the cluster before training. 

### Provided model and data

The course uses a byte-level BPE tokenizer with a fixed vocabulary of **512** tokens. It was trained on the TinyStories training split only; the same tokenizer is used on the validation and test splits. A token can contain one or more bytes. The prepared data and tokenizer require no additional packages or preprocessing.

| Setting | Value |
| :--- | :--- |
| Transformer blocks | 6 |
| Embedding size | 256 |
| Attention heads | 8 |
| Context length | 128 tokens |
| Vocabulary size | 512 |
| Baseline parameters | Approximately 4.90M |
| Batch size / training steps | 16 / 5,000 |

## 2. Implement the model (Problem 2 Part A)

Complete the five TODO regions in `model.py`. The comments guide you through each task:

| TODO | Task | Points |
| :--- | :--- | ---: |
| 2a | Masked multi-head attention | 20 |
| 2b | Transformer block (Add & Norm) | 10 |
| 2c | GPT forward (embedding, blocks, final linear layer) | 10 |
| 2d | Next-token cross-entropy loss | 5 |
| 2e | Text generation | 5 |

The baseline model (Problem 2) uses Add & Norm after each attention and FeedForward sublayer, matching the lecture diagram. The model layers, splitting and joining attention heads, data batching, and training loop are provided. Follow the TODO comments. You must implement the attention calculation yourself. Do not use prebuilt attention or Transformer modules (including `nn.MultiheadAttention` and `F.scaled_dot_product_attention`). Do not load pretrained weights.

For Problem 2, edit only the TODO regions in `model.py`. For Problem 3, use `model_refined.py` and `model_refined_config.py` or add new training configurations. Leave the other provided code and settings unchanged.

```bash
python -m unittest discover -s tests -v
```

Tests may fail before all the related TODOs are implemented. Commit your implementation as you work.

## 3. Train, evaluate, and generate (Problem 2 Part B)

The submitted checkpoint can be evaluated directly. For retraining, use a fresh output path or move the existing run directory outside the repository first. The trainer rejects nonempty output directories. This also applies to the scripts in Section 4.

```bash
python train.py --out runs/baseline --device auto
python evaluate.py --checkpoint runs/baseline/best.pt --split val
python evaluate.py --checkpoint runs/baseline/best.pt --split test
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"
```

`--device auto` selects an available CUDA, or CPU device. Use `--device cuda:0` for a specific GPU. Default training uses batch size 16, 5,000 steps, and the provided model and training settings.

Training saves `best.pt`, `last.pt`, and `summary.json` in the output directory. The best checkpoint is selected using the validation loss. Evaluation saves `val_metrics.json` or `test_metrics.json` next to the checkpoint. The sample command prints generated text. Record your full-run results in the table above and include a generated example and a short discussion in your report. Use the provided settings for Problem 2. A separate experiment log is not required.

## 4. Further improvements (Problem 3)

All runs used the provided TinyStories BPE-512 data, context 128, batch size 16 and validation procedure. The selection metric is validation PPL. The test split was reserved for Problem 2.

### Matched training budget (seed 2026, 5,000 steps)

| Method | Heads | Dropout | Peak LR | Norm | Validation PPL ↓ | Parameters | Run script |
|---|---:|---:|---:|---|---:|---:|---|
| Baseline | 8 | 0.10 | 0.0003 | Post | 8.1753 | 4,902,400 | Section 3 |
| Four heads | 4 | 0.10 | 0.0003 | Post | 8.2094 | 4,902,400 | [heads](experiments/heads.sh) |
| Lower dropout | 8 | 0.05 | 0.0003 | Post | 7.8219 | 4,902,400 | [drop](experiments/drop.sh) |
| Higher LR | 8 | 0.10 | 0.0006 | Post | 6.2836 | 4,902,400 | [lr](experiments/lr.sh) |
| Dropout + LR | 8 | 0.05 | 0.0006 | Post | 5.9749 | 4,902,400 | [drop_lr](experiments/drop_lr.sh) |
| Pre-LN | 8 | 0.10 | 0.0003 | Pre | 6.8716 | 4,902,912 | [pre](experiments/pre.sh) |
| Pre-LN + dropout + LR | 8 | 0.05 | 0.0006 | Pre | **5.6820** | 4,902,912 | [pre_drop_lr](experiments/pre_drop_lr.sh) |

The combined model reduced PPL by 30.50% with 512 additional parameters from the final LayerNorm. The largest single improvement came from raising the peak learning rate. Fewer heads slightly increased PPL.

### Additional training and paired replications

The selected configuration trained from scratch for 12,000 steps reached **4.6227 validation PPL** with 4,902,912 parameters. Relative to the 5,000-step baseline, this is a 43.46% reduction with 2.4 times the token budget and a longer cosine schedule.

| Seed | Baseline (5k) | Selected (5k) | PPL reduction |
|---|---:|---:|---:|
| 2027 | 8.2191 | 5.6598 | 2.5593 |
| 2028 | 8.2272 | 5.7134 | 2.5138 |

The two new seeds gave a mean paired reduction of 2.5365 (sample SD 0.0321). See [run metrics](experiments/results.csv) for the ten follow-up runs.

### Reproduction

Evaluate the [5,000-step checkpoint](runs/pre_drop_lr/best.pt) and [12,000-step checkpoint](runs/long_pre_drop_lr/best.pt) directly. The evaluation script restores model settings from each checkpoint.

```bash
python evaluate.py --module model_refined --checkpoint runs/pre_drop_lr/best.pt --split val
python evaluate.py --module model_refined --checkpoint runs/long_pre_drop_lr/best.pt --split val
```

For training from scratch, run each command from the repository root in a POSIX shell with fresh output directories. The default refined configuration reproduces the initial four-head trial. The other scripts set HW8_HEADS, HW8_DROP and HW8_PRE explicitly for training. The paired baseline scripts use the original model.

```bash
sh experiments/heads.sh
sh experiments/drop.sh
sh experiments/lr.sh
sh experiments/drop_lr.sh
sh experiments/pre.sh
sh experiments/pre_drop_lr.sh
sh experiments/long_pre_drop_lr.sh
sh experiments/base_2027.sh
sh experiments/pre_drop_lr_2027.sh
sh experiments/base_2028.sh
sh experiments/pre_drop_lr_2028.sh
```

## 5. Submit

Prepare one report covering Problems 1 and 2; a paper template is not required. The main text must not exceed 8 pages, excluding references. Add Problem 3 only if attempted.

Suggested sections: Problem 1 answers, Problem 2 implementation and test results, training/evaluation results and generated text, optional methods and results (if attempted), references if used.

Your public GitHub repository should contain your completed code, the result table and reproduction commands in this README, `report/final_report.pdf`, and your best checkpoint (`best.pt`). If you attempt Problem 3, include the corresponding code and settings. Keep the repository public throughout grading.

Keep all provided files and directories. You do not need to manually remove training outputs or cache files before committing. The provided `.gitignore` excludes unnecessary files while retaining `best.pt` in each run directory under `runs/`.

Submit **both your GitHub URL and final report PDF to PLMS** by December 26, 2026, 23:59 KST. The PDF must match the report in GitHub. Submissions up to 24 hours late receive a 50% penalty; submissions after December 27, 2026, 23:59 KST are not accepted.

Do not commit credentials or duplicate datasets.
