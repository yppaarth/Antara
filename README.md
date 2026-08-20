# Antara Turn Detection

Audio-only end-of-turn detection for voice agents, with a focus on Hindi and
Hinglish-style pauses/fillers.

The project is packaged as a Kaggle notebook (`antara.ipynb`). The notebook
writes the small Python modules it needs, streams the training data from
Hugging Face, trains a compact classifier, evaluates it, and saves the final
checkpoint as a Kaggle artifact.

## Problem

Turn detection decides whether a user has finished speaking or is only pausing.
For Indian voice traffic this is easy to get wrong: speakers often pause around
code switches, use fillers such as `matlab`, `haan`, `toh`, `na`, `actually`,
and `like`, and may hold the floor longer than a fixed silence threshold
expects.

The target behavior is:

- do not cut the user off after a filler or thinking pause;
- do respond quickly when the turn is genuinely complete;
- keep inference small enough for a real-time voice pipeline.

## Data

The notebook uses:

`pipecat-ai/smart-turn-data-v3.2-train`

Important fields:

| Column | Use |
| --- | --- |
| `audio` | 16 kHz audio clip ending at the decision point |
| `endpoint_bool` | label, where true means end-of-turn |
| `language` | used for Hindi/English slicing and sampling |
| `midfiller`, `endfiller` | used for filler-heavy evaluation slices |
| `synthetic` | used to compare synthetic vs real rows |
| `dataset` | source tag retained in the manifest |

The data is streamed instead of downloaded in one shot. Each kept example is
written as a WAV file and indexed in `data/manifest.csv`. Train/validation/test
splits are deterministic from the row id, so the same capped run gives stable
splits.

For this run, Hindi rows and `endfiller` rows are oversampled by duplicating
manifest entries. The underlying audio files are not duplicated.

## Model

The main model is a Whisper-Tiny encoder with a small binary classification
head:

```text
16 kHz mono audio
  -> Whisper log-mel features
  -> Whisper-Tiny encoder
  -> mean pool + max pool
  -> concatenate prosody features
  -> MLP head
  -> P(end_of_turn)
```

The added prosody features are deliberately simple:

- trailing silence duration;
- pitch slope near the end of the clip;
- energy slope near the end of the clip;
- voiced-frame ratio;
- filler-template similarity from short reference clips, if provided;
- clip duration.

There is also a `cnn_bigru` fallback model in the notebook for faster smoke
tests, but the saved run uses the Whisper model.

## Training Setup

The first epoch freezes the Whisper encoder and trains only the head. Later
epochs unfreeze the encoder and continue with a lower learning rate.

The loss uses:

- positive-class weighting from the train split;
- extra sample weight for real recordings compared with synthetic rows.

The default notebook configuration is intentionally capped:

```python
MAX_ROWS = 20000
EPOCHS = 5
BATCH_SIZE = 16
HIN_OVERSAMPLE = 2
ENDFILLER_OVERSAMPLE = 2
REAL_UPWEIGHT = 2.0
```

Set `MAX_ROWS = None` only when the Kaggle disk budget is enough for the full
dataset.

## Evaluation

The evaluation cell reports:

- precision, recall, and F1;
- false-cutoff rate for non-EOU filler cases;
- missed-turn rate for true EOU cases;
- language-level filler slices;
- real vs synthetic error rate;
- p50/p95 latency on the selected device.

The current notebook output is preserved in `antara.ipynb`. I did not clear or
re-run the cells because the training run is expensive.

## Files

```text
antara.ipynb        Kaggle notebook with data prep, module generation, training, evaluation
checkpoints/best.pt saved model checkpoint from the run
README.md           project notes
```

The notebook writes these modules at runtime:

```text
device_utils.py
features.py
hinglish_augment.py
model.py
train.py
evaluate.py
```

## Running

Open `antara.ipynb` on Kaggle, enable GPU and Internet, then run the cells in
order. If Hugging Face rate limits the dataset request, add `HF_TOKEN` as a
Kaggle secret.

For quick iteration, keep `MAX_ROWS` capped. For a final run, increase the cap
or set it to `None`, then re-run data prep, training, evaluation, and artifact
checks.

## Notes

The dataset is useful for acoustic EOU/non-EOU supervision, but it is not a
perfect Hinglish benchmark. A stronger next step would be a small manually
labelled Hinglish validation set with genuine completions, mid-sentence pauses,
and filler-then-pause examples.
