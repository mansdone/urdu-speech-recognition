# Urdu Speech Recognition — Fine-tuned Wav2Vec2 XLS-R

Automatic speech recognition for Urdu, built by fine-tuning
[`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m)
(300M parameters, pretrained on 436K hours of speech across 128 languages) on the
Mozilla Common Voice 17 Urdu split (via the [`fsicoli/common_voice_17_0`](https://huggingface.co/datasets/fsicoli/common_voice_17_0)
community mirror — Mozilla moved official downloads to the [Mozilla Data Collective](https://datacollective.mozillafoundation.org) in Oct 2025)
using CTC (Connectionist Temporal Classification).

🤗 **Model:** [`mansdone/wav2vec2-xls-r-300m-urdu`](https://huggingface.co/mansdone/wav2vec2-xls-r-300m-urdu) · 🎙️ **Try it:** [run the demo in Colab](notebooks/demo_colab.ipynb) (one click, launches a public Gradio link)

## Results

Evaluated on the full held-out Common Voice 17 Urdu test split (4,056 clips):

| Model | WER | CER |
|---|---|---|
| XLS-R 300M, zero-shot (untrained CTC head) | ~100% | ~100% |
| **XLS-R 300M, fine-tuned (this repo)** | **34.6%** | **11.5%** |

The gap between character and word error rate is characteristic of greedy CTC decoding with no
language model: the acoustic model gets ~89% of characters right, but a single wrong character
invalidates the whole word. Adding an n-gram language model at decode time is the natural next
step (see below).

## Future work

- **KenLM n-gram decoding** — beam search with a word-level language model typically recovers
  5–10 WER points on CTC models by rejecting non-words.
- **Train on the unvalidated split** — Common Voice ships ~136K additional unvalidated Urdu clips
  (vs. 9.4K validated); semi-supervised filtering could expand the training set by an order of magnitude.
- **Full learning-rate schedule** — the reported checkpoint stopped at ~72% of the planned schedule
  (Kaggle's 12-hour session cap), so the LR never fully annealed; a completed run should improve slightly.

## How it works

1. **Data** — Common Voice 17 Urdu (train+validation for training, test held out). Transcripts cleaned of punctuation; clips resampled 48kHz → 16kHz; clips > 12s dropped.
2. **Tokenizer** — character-level CTC vocabulary built from the corpus (`Wav2Vec2CTCTokenizer`), with `[PAD]` doubling as the CTC blank token.
3. **Features** — raw waveform normalized to zero-mean/unit-variance (`Wav2Vec2FeatureExtractor`).
4. **Model** — pretrained XLS-R encoder + freshly initialized CTC head sized to the vocab. Convolutional feature encoder frozen; transformer layers fine-tuned.
5. **Training** — HF `Trainer`, fp16 + gradient checkpointing, dynamic per-batch padding, effective batch size 16, LR 3e-4 with 500 warmup steps, 30 epochs on a Kaggle P100.
6. **Evaluation** — Word Error Rate via `evaluate`/`jiwer`.
7. **Deployment** — model + processor pushed to the HF Hub; Gradio app on HF Spaces transcribes microphone input in real time.

## Repo layout

```
notebooks/urdu_asr_training.ipynb    # full training pipeline (runs on Kaggle GPU)
notebooks/evaluate_checkpoint.ipynb  # inference-only WER/CER evaluation of a published checkpoint
notebooks/demo_colab.ipynb           # one-click public Gradio demo (Colab, free)
app/app.py                           # same Gradio app, for local use or an HF Space
```

## Run it yourself

1. Create an HF token (write access) at huggingface.co/settings/tokens — the dataset mirror is ungated, the token is only for pushing the model.
2. Upload `notebooks/urdu_asr_training.ipynb` to [Kaggle](https://www.kaggle.com/code), add the token as a secret named `HF_TOKEN`, enable a GPU accelerator + internet.
3. Run all cells (~4–8h). The final cells push the model to your HF account.
4. Try the model: open `notebooks/demo_colab.ipynb` in Colab and Run All — it prints a public
   `*.gradio.live` link. To run locally instead: `pip install -r app/requirements.txt && python app/app.py`.
   (`app/` is also ready to drop into a Hugging Face Space, which now requires a PRO plan.)
