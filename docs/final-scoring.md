# How the held-out clips were scored

The rule below was fixed before any held-out clip was transcribed with a trained model. One part was changed after a result had been seen; it is marked.

## What was compared

- **This model:** the 4-bit file of the page, run on a CPU with the code of the page, the cut of endless repeats included.
- **Main comparison:** Cohere Transcribe 2 Nano, its starting point, in the same 4 bits with the same code.
- **Second comparison:** Cohere Transcribe 2 with 2 billion parameters, not tuned, in full precision on a CPU. On 100 validation clips it wrote the same text, character for character, as on a T4.

All 2,011 clips were transcribed by all three before any score was computed. The hashes of the model, the sound, the code and the label tables were checked before scoring.

## What each result would mean

Read from top to bottom, on the test set unless stated otherwise.

| Result | Consequence |
| --- | --- |
| On test and hard together, one substance written for its partner, in the pairs that the labels had mixed up, in more than 2 places, or a medical name right clearly less often than by the starting point (at least 3 places and 20% of its places fewer), or insulin right less often | Not released, however good the other numbers are |
| Sentences wholly in English more than 10 points worse than the starting point (19 clips) | Not released |
| The 95% interval of the difference in wrong words lies wholly below 0 | Released |
| The interval contains 0 | Reported as unclear, not released as an improvement |
| The interval lies wholly above 0 | Not released |

"Hears medical terms better" may be written only if the interval for terms lies wholly above 0. "Better than the 2-billion model" may be written only if the interval against it lies wholly below 0.

## What happened

| Condition | Measured |
| --- | --- |
| A name written as its partner, in the pairs that the labels had mixed up | 0 of 93 places (59 of them insulin), starting point 0; swaps between other substances were not counted |
| Name with the largest loss | bilirubin, 67 of 89 places against 70 |
| Insulin | 58 of 59 places, starting point 55 |
| Sentences wholly in English | 17.4% wrong words, starting point 17.7% |
| Wrong words, test | −2.35 points (−2.82 to −1.89): released |
| Medical terms, test | +13.1 points (+9.1 to +17.4) |
| Wrong words against the 2-billion model, test | +0.36 points (−0.12 to +0.86): not better |

## The part that was changed

Before the held-out clips, the 4-bit file was checked on 1,349 validation clips against the **uncompressed** starting point. It failed: "babesia", 7 places in one video, was right once against 4 times. Before compression, this model also had 4 of 7. The starting point compressed in the same way had it right once too, so the loss comes from compression.

The check was then changed to compare models compressed the same way. This was decided after the result had been seen, when it was already known that the file would pass the new check. The first check stays recorded as failed. Two things were added at the same time: the condition on names in the first row of the table above, and the rule that failing any blocking condition ends the attempt, without trying another mix, seed or compression on the same clips.

The scores belong to the file for the CPU. The file for graphics cards was only compared with it by text, on a CPU: 298 of 300 validation clips are the same.
