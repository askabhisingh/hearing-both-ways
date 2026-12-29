# Listening notes

**Could I hear the watermark? No, not in any of 10 rounds.**

People aren't meant to notice the watermark, so I checked with my own ears. In each round I heard the same six seconds of speech twice, as
A and B. One version was watermarked and I didn't know which. I could replay them as often as I liked. Some rounds also had noise or MP3
compression, applied the same way to both versions. I wrote my notes before seeing the answers.

| Round | Edit | Watermarked | My answer | What I noticed |
|---|---|---|---|---|
| 1 | Heavy noise | B | Can't tell | Noise like rain behind the voice, but I could make out the words. Maybe a gap between words in B, but I wasn't sure. |
| 2 | MP3 | A | Can't tell | Clear voice, no background. Basically no difference. |
| 3 | None | A | Can't tell | Sounded a bit AI-generated to me, because of the pauses between words. Same in both. |
| 4 | Light noise | B | Can't tell | Small background noise, the same in both. |
| 5 | None | A | Can't tell | Like someone giving a lecture into a microphone. Very clear. |
| 6 | None | A | Can't tell | A storytelling voice. I replayed it several times and it felt the same. |
| 7 | MP3 | B | Can't tell | Clear, like someone talking about a person. No difference. |
| 8 | None | B | Can't tell | Clear, no background noise. |
| 9 | Heavy noise | A | Can't tell | A lot of noise, but I could still understand the speaker. |
| 10 | Light noise | B | Can't tell | Faint noise, like audio from a 1950s or 60s movie. |

## What a detector found

I ran one of my trained detectors, the two-way LSTM, on the same clips. It marked every watermarked clip in full and nothing in the others.
That's only 10 pairs, and it does make mistakes on the full test (scores are in the [README](README.md)).

## What I took from it

By ear, I had nothing to go on. The detector found a signal I couldn't hear, so checking for this watermark takes a tool.

This is one listener and 10 rounds, so it shows what I could hear, not what everyone can.

The speech is real people reading audiobooks, from [LibriSpeech](https://www.openslr.org/12). The watermark was added with
[AudioSeal](https://github.com/facebookresearch/audioseal).
