# VN Medical Speech Recognition

Transcribes spoken Vietnamese medicine, where drug, bacteria and enzyme names arrive in English. A 450-million-parameter model, fine-tuned for this and stored in 4 bits, runs in the browser tab, so a recording never leaves the visitor's machine.

**Live demo:** https://tranlynhathao.github.io/VN-Medical-Speech-Recognition/

<p align="center"><img src="docs/diagrams/overview-en.svg" width="830" alt="Two stages. Done once, on a cloud GPU: medical videos with transcripts in Vietnamese with names of drugs, bacteria and enzymes; the labels are corrected, both names of substances that were written wrongly and last words that are not spoken; a model of 450 million parameters is fine-tuned with a very small learning rate. The result, 371 MB, goes to the visitor's browser: sound from the microphone or a file stays on the machine, the 4-bit model runs on the graphics card or else on the CPU, and the transcript shows word times, medical terms and the words the model is unsure of."></p>

<p align="center"><img src="docs/img/demo.jpg" width="830" alt="The page on one screen. Left, the list of recordings with how many places in each are left to check. Middle, the transcript in timed lines: medical terms in green, a word the model is unsure of in amber, words that differ from the label of the data set underlined in red. Right, every place to listen to again, with its time, the reason, what the label says, and buttons to correct it or mark it as heard. Below, the sound with the terms on a track above it and all other words on a track below."></p>

The page lists every place in the transcript that a person should listen to again: medical terms, numbers, and words the model is unsure of. Each plays with one click and can be corrected in place. Several recordings can be opened together, and the result is saved as text or subtitles.

## Results

Held-out clips, transcribed and scored once, after the model, the code and [the rule for what to do with each result](docs/final-scoring.md) were fixed. All three models heard the same recordings. The two small ones ran in 4 bits on a CPU with the code of the page, the large one in full precision.

| Model | Parameters | Wrong words, test | Medical terms right, test | Wrong words, hard | Medical terms right, hard |
| --- | --- | --- | --- | --- | --- |
| **This model** | 450M | **8.40%** | **70.5%** | 12.17% | 48.5% |
| Cohere Transcribe 2 Nano, its starting point | 450M | 10.75% | 57.4% | 14.08% | 44.9% |
| Cohere Transcribe 2, not tuned | 2B | 8.04% | 69.3% | **11.03%** | **59.7%** |

Test: 1,353 clips, 2.7 hours, from channels that training never saw; 18 of them are not scored, because it stays unclear which substance is named. Hard: 658 clips, 1.3 hours, the dataset's own difficult set.

- **Better than its starting point on both sets.** On the test set 2.35 points fewer wrong words (95% interval 1.89 to 2.82) and 13.1 points more terms (9.1 to 17.4). On the hard set 1.91 points fewer (1.47 to 2.37) and 3.7 points more (1.3 to 6.2).
- **No clear difference from a model four times its size on the test set:** 0.36 points more wrong words (−0.12 to +0.86), 1.2 points more terms (−2.0 to +4.4).
- **Worse than that larger model on the hard set:** 1.13 points more wrong words (0.56 to 1.72) and 11.1 points fewer terms (8.0 to 14.3).
- **Intervals** come from a paired bootstrap over videos, because clips of one video resemble each other.
- **What is counted:** only the reference words that are in the recording, with the names of substances corrected as described below. A term counts when every letter of it is right. Against the labels as published, wrong words on the test set are 12.30%, 14.67% and 11.96%.

### A safety check that failed

Before the held-out clips were opened, the 4-bit file had to pass a check on validation clips: no medical name may be heard clearly less often than by the model it started from. **It failed.** "Babesia", spoken 7 times in one video, came out right once; both uncompressed models had it 4 times.

| "Babesia" right, of 7 | Uncompressed | 4 bits |
| --- | --- | --- |
| Starting point | 4 | 1 |
| This model | 4 | 1 |

The loss comes from the compression, not from the training. The check was therefore changed to compare two models compressed the same way. This was decided **after the result had been seen**, when it was already known that the file would pass the new check. An earlier version of this README promised the check against the uncompressed model; that promise was changed with it. In exchange, the same check on the held-out clips became a condition for release, and failing it would have ended the attempt, with no other mix, seed or compression tried on the same clips.

On the held-out clips no name crossed the limit of 3 places and 20%. The largest loss was "bilirubin", right in 67 of 89 places against 70. Among the pairs of names that the labels had mixed up (93 places, 59 of them "insulin"), none was written as its partner. Swaps between other substances were not counted.

## What made the difference

- **Labels that are not in the sound.** Clips of the dataset are cut at whole seconds, so many stop before their transcript does; about 5% of the validation words are never spoken. A model trained on them learns to invent endings. When four untrained models all leave out the end of a transcript, that end is removed before training.
- **Labels that name another substance.** The published transcripts write "inulin", a dietary fibre, in most places where the speaker says "insulin". A model tuned on them learned to do the same: it wrote the wrong one of two such names in 43 of 97 places, the untrained model in 1. Seven pairs of names are now corrected, each place only on the votes of four untrained models or, where these are too few, on the clear places of the same video. A clip that stays unclear is left out of training and scoring.
- **Half of the training.** The released weights lie halfway between the starting model and the fully trained one. The full training makes fewer mistakes in Vietnamese (7.1% wrong words against 7.95% on validation clips), but it loses names that the starting model knew and gets worse at sentences spoken wholly in English. Halfway was the largest step that met limits set beforehand, with two random seeds.
- **A split without leaks.** The published splits share videos between training and test. Here no video and no channel stands in two of training, validation and test, and 1,768 clips are left out because they share a video or a text with a scored part.
- **A very small learning rate, 3e-6.** In the first trial, 1e-4 damaged what the model already knew.
- **English kept alive.** The few training clips spoken wholly in English are repeated four times. On 19 held-out clips of this kind the model makes as many mistakes as its starting point (17.4% and 17.7%).

## In the browser

- **Little is lost on average.** On validation clips, 4-bit storage adds 0.07 points of wrong words (−0.08 to +0.21). A single rare name can still suffer, as "babesia" shows.
- **Two files.** 371 MB for a graphics card, 543 MB for a CPU. The scores belong to the CPU file. The file for graphics cards was not scored; run on a CPU, it wrote the same text on 298 of 300 validation clips. One of the two differences is a comma, the other replaced "nhu mô gan" (liver tissue) with an invented word.
- **Speed.** On an Apple M1, a 15-second clip takes about 3 s on the graphics card and 13 s on the CPU.
- **Words it is unsure of are marked.** On the test set that is 3.8% of the words. 64% of them are really wrong. They cover 38% of the wrong words that were written and about 29% of all errors, because a word that was left out has no mark. The rest of the text still needs a reader.
- **Endless repeats are cut.** A model of this kind sometimes writes one phrase over and over.
- **Offline.** After the first visit the page and the model open without a network.

## Limits

- **A person has to check the text.** One wrong letter can make another drug. This is not for diagnosis, prescriptions or records without a reader.
- **Lectures, not clinics.** The recordings are medical videos. Noisy rooms, several people talking at once and telephone sound were not measured.
- **Rare names.** About half of the terms of the hard set are written with at least one wrong letter, and compression makes some names worse.
- **Speakers it may know.** 248 of the 658 hard clips come from channels that are also in the training set. The test set shares no known channel with it. The starting model may have learned from any of these public videos.
- **Part of the gain is spelling.** The model learned how this dataset writes numbers and names. Common variants count as equal, but not all of them.
- **One of two trained models was scored.** The second seed gave nearly the same result on Vietnamese validation clips, but was 5.1 points worse than the starting point on the 15 clips wholly in English.
- **Vietnamese only.** Sentences wholly in English are no better than before.
- **It does not know who is speaking.**

## Run it

```bash
node web/tools/serve.mjs                     # the page, http://localhost:8123
uv sync --group train --group browser        # Python 3.12
uv run pytest                                # scoring, splitting, label correction, training, conversion
node --test web/test/*.test.mjs                        # add playwright to include the tests of the page
```

Data and training, in order:

| Step | Command |
| --- | --- |
| ViMedCSS to 16 kHz FLAC | `python scripts/prepare_audio.py WORK_DIR` |
| Split by channel | `python scripts/make_split.py WORK_DIR` |
| Transcribe with the untrained models | `python jobs/transcribe.py MODEL LIST.tsv AUDIO OUT.jsonl` |
| Correct names of substances | `python scripts/repair_labels.py WORK_DIR WORK_DIR/meta/repairs.tsv --heard A.jsonl --heard B.jsonl ...` |
| Training lists | `python scripts/make_lists.py labels WORK_DIR CLIPS.tsv OUT_DIR NAME --absent-from A.jsonl B.jsonl ...` |
| Fine-tune (a T4 is enough) | `python jobs/train.py BASE TRAIN.tsv VALID.tsv AUDIO OUT --lr 3e-6 --batch-seconds 80 --accumulate 4 --epochs 3` |
| Mix with the starting weights | `python jobs/blend.py BASE TUNED OUT 0.5` |
| Score, with intervals | `python scripts/compare.py score WORK_DIR valid ABSENT.tsv OURS.jsonl OTHER.jsonl` |
| Check that no substance is written for another | `python scripts/substances.py WORK_DIR valid ABSENT.tsv OURS.jsonl` |
| Convert to 4-bit ONNX | `python scripts/to_browser.py ONNX_REPO BASE.safetensors TUNED.safetensors OUT` |
| Score the held-out clips once | `python scripts/final_score.py WORK_DIR NEW_DIR OURS.jsonl ORIGINAL.jsonl LARGER.jsonl --lock LOCK.json` |

## Sources

- **Model:** [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Apache 2.0).
- **Data:** [ViMedCSS](https://huggingface.co/datasets/tensorxt/ViMedCSS) (CC BY 4.0), described in [arXiv:2602.12911](https://arxiv.org/abs/2602.12911). The recordings are not in this repository, apart from four short samples of the demo, each with a link to its video.
- **Runtime:** [Transformers.js](https://github.com/huggingface/transformers.js) with ONNX Runtime Web.

Code: Apache 2.0. Fonts: Literata and IBM Plex Sans (OFL 1.1). Icons: Tabler (MIT).
