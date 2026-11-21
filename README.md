# Djembe: generating the Malian jembe soloist with a graph network

[Corpus (OSF)](https://doi.org/10.17605/OSF.IO/M652X) · [Corpus erratum](docs/CORPUS_ERRATUM.md) · [Cluster runs](slurm/README.md) · [Earlier explorations](archive/README.md)

[![tests](https://github.com/clementdumeril/Djembe/actions/workflows/tests.yml/badge.svg)](https://github.com/clementdumeril/Djembe/actions/workflows/tests.yml)

A model learns how the soloist of a Malian jembe ensemble plays (where it strikes, how early or late, how hard) from the 15 recorded performances of the IEMP Malian Jembe corpus, then improvises new solos over the real accompaniment. The study compares three families of networks given exactly the same information (a graph network, a multilayer perceptron and a transformer), then asks which design of graph network works best.

## The study

1. **Corpus to grid.** Each performance becomes a grid: per cycle, 12 pulses x 4 drums (soloist, accompanying jembe, two dunduns), and in each cell whether the drum strikes, the intensity of the stroke (z-scored log peak) and its offset from the even pulse (fraction of a pulse). The offsets are the micro-timing, the "feel" of each piece.
2. **Model of the soloist.** From a window of 4 cycles (3 played, the 4th being played now, with the whole accompaniment), the model plays the soloist's 12 pulses in order: a probability of striking, then a Gaussian for the offset and one for the intensity if it strikes, given everything before.
3. **Three families, same inputs, same training, same scores** ([`djembe/archs.py`](djembe/archs.py), [`djembe/transformer.py`](djembe/transformer.py)):

   | Model | Parameters | Structure given to the model |
   | :-- | --: | :-- |
   | Graph network (GNN) | 56 k | The cycle graph: each cell is a node, edges to the next pulse, to the other drums at the same pulse, to the same pulse one cycle earlier; relational message passing, 3 layers |
   | MLP | 59 k | None: the window flattened into one vector |
   | Transformer | 60 k and 181 k | Time order: encoder over the accompaniment, causal decoder over the soloist, relative attention (Music Transformer style) |
   | B1, B2 | | References without learning: per-position statistics, and a Markov chain |

4. **Design of the graph network**, one change at a time: aggregation of messages (mean, sum, max, attention), one weight matrix per edge type or one shared, each edge type removed, depth (1 to 6 layers), width (32 to 128).
5. **Generated solos and their analysis.** Every model improvises the soloist of every held-out performance; the solos are compared with the real soloist (strike profile, timing, intensities, how often figures are repeated or varied) and rendered to audio with CC0 drum samples.

Models are always scored on performances they never saw: leave-one-take-out (the rhythm is known from other takes) and leave-one-piece-out (a rhythm never heard), 3 seeds, negative log-likelihood in nats, Wilcoxon tests take by take.

## Status

The study runs on a Slurm cluster ([`slurm/README.md`](slurm/README.md)); results will be added here. An earlier run of the same graph network and transformers ([archive](archive/README.md), J6) found the graph network better than a same-size transformer on a rhythm never heard on all 15 held-out takes, for strikes, offsets and intensities.

## Install and quick start

Python 3.11.

```bash
git clone https://github.com/clementdumeril/Djembe.git && cd Djembe
pip install -e ".[dev,train,audio]"    # train: torch; audio: soundfile
python -m pytest -q
python -m djembe.dataset download      # annotations only, about 10 MB from OSF
python -m djembe.dataset build         # output/events.csv
python experiments/study/run.py --protocol take --index 0 --seeds 0 --epochs 2 --models GNN MLP   # quick check on one take
python -m djembe.render output/<grid>.npz output/solo.wav --solo-emphasis 1.6                    # listen to a generated grid
```

## Code

| Path | Role |
| :-- | :-- |
| [`djembe/dataset.py`](djembe/dataset.py), [`grid.py`](djembe/grid.py) | OSF download, event table, frozen splits, cycle grid and graph edges |
| [`djembe/solo_seq.py`](djembe/solo_seq.py) | The soloist task: windows, training on random prefixes, scoring, stroke-by-stroke generation |
| [`djembe/archs.py`](djembe/archs.py), [`gnn.py`](djembe/gnn.py) | Graph network and its variants, flat MLP |
| [`djembe/transformer.py`](djembe/transformer.py), [`baselines.py`](djembe/baselines.py) | Transformer with relative attention; B1 and B2 |
| [`djembe/solo.py`](djembe/solo.py) | Comparing a generated soloist with the real one |
| [`djembe/strokes.py`](djembe/strokes.py), [`stroke_types.py`](djembe/stroke_types.py), [`render.py`](djembe/render.py) | Bass, tone or slap from the audio and their model; rendering to audio |
| [`experiments/study/`](experiments/study/), [`slurm/`](slurm/) | The study runner and summary; cluster job array |
| [`tests/`](tests/) | Splits without leakage, every architecture on the same task, nothing from the corpus committed |
| [`archive/`](archive/README.md) | Earlier explorations (recognition, symmetry, humanizing a cycle, live prototype, figure memory) |

## Limitations

- 15 takes, 3 pieces, one dundun player, the same sessions: results hold within this corpus.
- Ornaments faster than one pulse (flams, rolls) are not in the annotations.
- Stroke types (bass, tone, slap) are read from the audio and agree with a player's ear at 75 % on 105 strokes.
- Generated audio is not published, nor anything rendered from the corpus' own recordings (corpus licence).

## Citation, license and credits

Code: MIT ([`LICENSE`](LICENSE), [`CITATION.cff`](CITATION.cff)). The corpus is CC BY-NC-ND 4.0 and is not redistributed; `djembe/dataset.py` downloads it from OSF. Drum samples: CC0, see [`assets/samples/CREDITS.md`](assets/samples/CREDITS.md).

- Polak, R., Tarsitani, S., & Clayton, M. (2018). *IEMP Malian Jembe* [Data set]. OSF. https://doi.org/10.17605/OSF.IO/M652X
- Clayton, M., et al. (2021). The Interpersonal Entrainment in Music Performance Data Collection. *Empirical Musicology Review, 16*(1), 65-84. https://doi.org/10.18061/emr.v16i1.7555
- Polak, R. (2010). Rhythmic feel as meter. *Music Theory Online, 16*(4). https://doi.org/10.30535/mto.16.4.4
- Polak, R., & London, J. (2014). Timing and meter in Mande drumming from Mali. *Music Theory Online, 20*(1). https://doi.org/10.30535/mto.20.1.1
- Huang, C.-Z. A., et al. (2018). Music Transformer. [arXiv:1809.04281](https://arxiv.org/abs/1809.04281), relative attention in the additive form of Raffel et al. (2020), [arXiv:1910.10683](https://arxiv.org/abs/1910.10683).
- Schlichtkrull, M., et al. (2018). Modeling relational data with graph convolutional networks. ESWC. [arXiv:1703.06103](https://arxiv.org/abs/1703.06103)
- Veličković, P., et al. (2018). Graph attention networks. ICLR. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)

Clément Dumeril · [clement.dumeril.net](https://clement.dumeril.net)
