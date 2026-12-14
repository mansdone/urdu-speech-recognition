"""Urdu speech-to-text demo — deployed as a Hugging Face Space.

Loads the fine-tuned Wav2Vec2 XLS-R model from the Hub and transcribes
microphone recordings or uploaded audio files.
"""

import gradio as gr
from transformers import pipeline

MODEL_ID = "mansdone/wav2vec2-xls-r-300m-urdu"

asr = pipeline("automatic-speech-recognition", model=MODEL_ID)


def transcribe(audio_path):
    if audio_path is None:
        return "Record or upload some Urdu audio first."
    # chunk_length_s lets the model handle clips longer than it saw in training
    return asr(audio_path, chunk_length_s=30)["text"]


DESCRIPTION = """
Speech recognition for **Urdu**, built by fine-tuning
[`facebook/wav2vec2-xls-r-300m`](https://huggingface.co/facebook/wav2vec2-xls-r-300m)
— a 300M-parameter model pretrained with self-supervision on 436,000 hours of speech
across 128 languages — on the Common Voice 17 Urdu corpus using CTC.

**Test-set performance:** 34.6% WER · 11.5% CER (4,056 held-out clips)

Record from your microphone or upload an audio clip. Transcription runs on CPU,
so expect a few seconds per clip.
"""

ARTICLE = """
---
**How it works:** audio is resampled to 16 kHz and normalized, the model emits a
character (or CTC blank) every ~20 ms, and greedy CTC decoding collapses repeats and
removes blanks to produce text. There is no language model at decode time, so most
remaining errors are single-character slips inside otherwise-correct words — which is
why the character error rate is roughly a third of the word error rate.

[Model card](https://huggingface.co/mansdone/wav2vec2-xls-r-300m-urdu)
"""

demo = gr.Interface(
    fn=transcribe,
    inputs=gr.Audio(sources=["microphone", "upload"], type="filepath", label="Urdu speech"),
    outputs=gr.Textbox(label="Transcription", rtl=True, lines=3),
    title="Urdu Speech Recognition — Wav2Vec2 XLS-R",
    description=DESCRIPTION,
    article=ARTICLE,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
