# Pronunciation review tool

*[Tiếng Việt](README.vi.md)*

A web application that runs on the teacher's computer. Learners read a given sentence, the tool highlights suspicious phones, and the teacher listens and confirms or corrects them. Recordings and labels stay on that computer.

![Review screen](../docs/review-tool.png)

## Run

From the repository root, after installing `requirements.txt`:

```bash
.venv/bin/python demo/server.py
```

Open http://127.0.0.1:8765/?lang=en. The first run downloads the phone recogniser (about 1.2 GB); later runs work offline. No GPU is needed.

| Option | Meaning |
|---|---|
| `--port 8765` | Port |
| `--data DIR` | Where recordings and labels are stored (default `demo/data`) |
| `--model PATH` | Local copy of the recogniser |
| `--device cpu` | Force CPU |

## Use

1. **Add readings:** enter a sentence, then record or choose audio files. With several files, the file names become learner codes.
2. **Review:** play the word that holds a highlighted phone and choose *Correct*, *Sounds like…* or *Missing*. Click any other phone to mark an error that the tool missed.
3. **Save:** choose *I heard the whole sentence* only if you did. Only these sentences update the error rates of the class.
4. **Class:** see frequent errors by phone, word and learner, and download the labels as CSV.

## How it learns

The tool fuses acoustic scores with one error rate per phone. A rate starts from learners of other first languages and moves with the teacher's labels:

`rate = (20 × starting rate + errors) / (20 + phones heard)`

For example, /z/ starts at 47%. After 20 checked instances with 18 errors, its rate is 69%. The recogniser is not re-trained.

Tested on the four Vietnamese speakers of L2-ARCTIC, with expert annotations in the role of the teacher, the tool reaches F1 0.614 before it has seen any Vietnamese label. About 3 in 10 highlighted phones are false alarms.

## Limits

- Read sentences only, up to 30 seconds and 60 words. Words outside the CMU dictionary are rejected by name.
- It has not been tested with real teachers or learners. Do not use it for grading.
- It ignores inserted phones, stress and intonation.
- It has no accounts or passwords: anyone who can use the computer can open the recordings. Ask learners for consent before recording, and delete recordings that are no longer needed.

## Test

```bash
.venv/bin/python tests/test_desk.py
```
