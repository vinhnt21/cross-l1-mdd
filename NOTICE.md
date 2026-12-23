# Licences

- **Code** is under the MIT licence (`LICENSE`).
- **Data derived from L2-ARCTIC** is not. The files in `records/` and `expected/`, and `demo/model.json`, contain utterance ids, phone labels, or statistics from L2-ARCTIC, which is licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They are shared under the same licence: non-commercial use only, with credit to the corpus (Zhao et al., "L2-ARCTIC: A non-native English speech corpus", Interspeech 2018). We aligned the labels with model scores. No audio is included.
- **speechocean762** (OpenSLR 101) is not included; only error statistics computed from it are.
- **Zero-shot checkpoints** (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, `facebook/wav2vec2-lv-60-espeak-cv-ft`) are downloaded from their publisher under their own terms.
