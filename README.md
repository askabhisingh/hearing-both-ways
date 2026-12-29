# Hearing Both Ways

**Does an audio model do better when it can hear what comes next?**

I tested this on one task: finding a hidden watermark in speech. In my small test, letting the model listen both forwards and backwards
helped every time. Switching to Mamba, a newer kind of model layer, didn't add to that.

![Scores for one-way and two-way versions of LSTM and Mamba, across eight versions of the test audio](figures/results.png)

## The idea in plain words

**What is an audio watermark?** A very quiet signal mixed into speech. People aren't meant to notice it, but software can look for it. One use
is marking AI-generated speech so it can be recognized later.

**What does the detector do?** It goes through a recording and marks which parts carry the watermark. This gets harder when the audio is
noisy, muffled or compressed.

**What is a memory layer?** A fraction of a second of noisy audio is hard to judge on its own, so the detector also uses what it heard around it.
The part that carries this information along is what I call the memory layer. It's the only part I changed.

**What are LSTM and Mamba?** Two kinds of memory layer. Both move through the audio step by step and keep a running summary of what they've heard.
LSTM dates from 1997 and is still widely used. [Mamba](https://arxiv.org/abs/2312.00752) is from 2023 and was designed for long sequences.

**Why try Mamba here?** Audio is a long sequence: 10 seconds becomes 500 steps in this setup. Researchers have also used two-way Mamba for a
related task, spotting fake speech ([RawBMamba](https://arxiv.org/abs/2406.06086), [Fake-Mamba](https://arxiv.org/abs/2508.09294)). I wanted
to see if it would help with watermarks too.

**What do one-way and two-way mean?** A one-way layer only knows what came before. A two-way layer also reads the audio backwards, so it knows
what comes after. It's like working out a mumbled word once you've heard the rest of the sentence.

## What I did

1. Took recordings of real people reading audiobooks and added a watermark to some parts, using the open-source
   [AudioSeal](https://github.com/facebookresearch/audioseal) tools.
2. Made eight versions of the test audio: one untouched, and seven with noise, echo, muffling or MP3 compression.
3. Built seven small detectors. They share the same first stage, which comes from AudioSeal and stays fixed. Only the memory layer differs.
4. Trained each one three times with the same recipe, then scored them on speakers they had never heard.

The score is overlap: how well the parts a detector marked line up with the parts that really had the watermark. 1 is a perfect match.

## What I found

- **Listening both ways helped both designs, on all eight versions.** With heavy noise, the LSTM went from 0.82 to 0.91 and Mamba from 0.81 to 0.91.
- **Mamba and LSTM came out about the same.** Their two-way versions were within about 0.01 of each other on seven of the eight. On pink noise
  (a deeper, rumbling noise), the LSTM scored higher, 0.85 against 0.78.
- **Another two-way design helped too.** A convolutional layer that sees about 5 seconds each way also scored higher than both one-way layers.

So in this setup, what the layer could hear mattered more than which kind of layer it was.

<details>
<summary><b>All the scores</b></summary>

| Memory layer | No edits | Echo* | MP3* | Light noise | Muffled + light noise | Heavy noise | Extreme noise* | Pink noise* |
|---|---|---|---|---|---|---|---|---|
| None | 0.81 | 0.75 | 0.70 | 0.53 | 0.52 | 0.40 | 0.35 | 0.38 |
| Convolution, short range | 0.97 | 0.92 | 0.89 | 0.73 | 0.72 | 0.54 | 0.42 | 0.47 |
| LSTM, one-way | 0.98 | 0.95 | 0.92 | 0.92 | 0.91 | 0.82 | 0.72 | 0.74 |
| Mamba, one-way | 0.98 | 0.95 | 0.92 | 0.91 | 0.90 | 0.81 | 0.68 | 0.68 |
| Convolution, long range | 0.99 | 0.97 | 0.96 | 0.96 | 0.95 | 0.89 | 0.78 | 0.77 |
| LSTM, two-way | 0.99 | 0.98 | 0.95 | 0.96 | 0.96 | 0.91 | 0.81 | 0.85 |
| Mamba, two-way | 0.99 | 0.98 | 0.95 | 0.96 | 0.95 | 0.91 | 0.82 | 0.78 |

\* Not used in training. Scores are overlap (IoU), averaged over three training runs. White noise is at 20 dB (light), 10 dB (heavy) and
5 dB (extreme). Pink noise is at 10 dB.

</details>

<details>
<summary><b>How I checked the results</b></summary>

- **Could the gaps be luck?** I resampled the 28 one-minute test recordings 10,000 times. The gain from listening both ways stayed above zero on all
  eight versions, for both LSTM and Mamba. For the LSTM with heavy noise it was +0.09 (95% interval 0.07 to 0.11). Between two-way Mamba and
  two-way LSTM, only two gaps were clear, on pink noise and a very small one on muffled audio. Both favored the LSTM.
- **Did Mamba just need other settings?** I tried a lower and a higher learning rate, and three times more training, with one run each. Two-way
  Mamba stayed at 0.90 to 0.91 with heavy noise. On pink noise the LSTM stayed ahead by 0.03 to 0.08, so the size of that gap is uncertain.
- **Is my Mamba layer correct?** I wrote it in plain PyTorch so it runs on a CPU. `test_ssm.py` confirms that its output matches the Hugging Face
  version when both have the same weights.

</details>

I also listened to 10 pairs of clips myself, and I couldn't tell which one had the watermark in any of them ([my notes](listening_notes.md)).

## What this does and doesn't show

- **The scores only compare these seven layers with each other,** in this setup. They don't say how good any of them would be in real use.
- **It's a small test.** One watermark, English audiobook speech, 100 minutes of training audio and 28 minutes of test audio.
- **The setup may favor LSTM.** The fixed first stage was originally trained together with an LSTM. Mamba might do better if everything were trained
  from scratch.
- **It's exploratory.** In a quick early try, two-way Mamba looked best, but I hadn't included a two-way LSTM. I added one before the main run, and the
  lead went away. I didn't write down predictions beforehand.
- **Listening both ways means waiting.** That's fine for a finished recording, but on live audio the model would have to wait to hear what comes next.

## Next questions

- **How much of what comes next does the model need?** If a fraction of a second gives most of the benefit, it might be practical for live audio too.
- **How does speed compare at a bigger scale?** These layers are tiny and ran on a CPU, so this project can't answer that. Larger versions of LSTM
  and Mamba on a GPU would be a proper test.

## Run it

```bash
pip install -r requirements.txt
python test_ssm.py
bash run.sh 150 42 1500 "0 1 2"
xargs -a sensitivity_jobs.txt -P4 -L1 python train.py
python analyze.py && python bootstrap.py && python figure.py
```

`run.sh` downloads about 2.2 GB of speech. The main run takes about 30 minutes on a 4-core CPU, and the settings check about the same again.

## Background and credits

In 2025 I explored putting Mamba into AudioSeal. I came back to the idea at the end of 2026 and started again at a small scale. All code and
numbers here are new.

The watermark and the detector's first stage come from [AudioSeal](https://github.com/facebookresearch/audioseal) by Meta (MIT). The speech is from
[LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).

Built with AI assistance (Claude Code). Released under the MIT License.
