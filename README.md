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

## Results

15 held-out takes x 3 seeds per protocol, 108 cluster tasks ([`results/study_take.json`](results/study_take.json), [`results/study_piece.json`](results/study_piece.json)). Negative log-likelihood of the real soloist, nats per pulse (strikes) or per stroke (offsets, intensities), lower is better:

| Model (parameters) | Seen rhythm: strikes / offsets / intensities | Never-heard rhythm: strikes / offsets / intensities |
| :-- | --: | --: |
| **GNN** (56 k) | **0.407 / -0.948 / 1.221** | **0.435 / -0.537 / 1.238** |
| Transformer, same size (60 k) | 0.423 / -0.844 / 1.243 | 0.548 / 0.411 / 1.340 |
| Transformer (181 k) | 0.436 / -0.704 / 1.355 | 0.590 / 1.055 / 1.538 |
| MLP (59 k) | 0.509 / -0.733 / 1.355 | 0.602 / 0.086 / 1.431 |
| Markov (B2) | 0.537 / -0.749 / 1.393 | 0.631 / 0.045 / 1.429 |
| Per position (B1) | 0.597 / -0.573 / 1.396 | 0.645 / -0.281 / 1.432 |

![Soloist prediction per held-out take for each model family](docs/figures/study_families.png)

- **GNN against MLP**: better on 15 of 15 takes for strikes and offsets in both protocols (Wilcoxon p = 0.0001). Given the same numbers without structure, the MLP is only slightly better than the Markov chain on strikes and worse on offsets.
- **GNN against the same-size transformer**: on a seen rhythm, better on 13 of 15 takes for strikes (p = 0.018) and 14 of 15 for offsets (p = 0.0009), intensities tie (10 of 15). On a rhythm never heard, better on 15 of 15 for strikes and offsets and 14 of 15 for intensities: the transformers stop placing the strokes (offsets worse than the per-position average of the other two rhythms). The larger transformer is worse than the smaller one.

### What the GNN really knows: the soloist echoes itself

The soloist does what it did at the same pulse one cycle earlier 77 % of the time, and repeats the previous cycle's whole figure in 26 % of cycles. A table of counts built only on that ("what did the soloist play at this pulse in the last three cycles", plus the previous pulse) predicts strikes at 0.425 on a seen rhythm and 0.461 on a never-heard one ([`experiments/study/tables.py`](experiments/study/tables.py), [`results/study_tables.json`](results/study_tables.json)):

![Networks against tables of counts](docs/figures/study_echo.png)

- On a never-heard rhythm, the best table beats the MLP and both transformers on every quantity, on 12 to 15 of 15 takes: they did not learn the general rule "look one cycle back", only the rhythms they saw.
- The GNN is the only network that learns at least the echo, and it adds a modest, consistent margin on top (seen rhythm: better than the best table on 13 to 14 of 15 takes; +0.02 nats on strikes, +0.13 on offsets, +0.06 on intensities). On a never-heard rhythm its offsets tie with the table.

### Which graph network

![Each design change against the reference GNN, per held-out take](docs/figures/study_design.png)

One change at a time from the reference (mean aggregation, one weight matrix per edge type, 3 layers, width 64):

- **What matters most is the previous-cycle edge** (each pulse linked to the same pulse one cycle earlier): without it the network loses on every take for strikes and intensities in both protocols, and on a never-heard rhythm its offsets become worse than the per-position model's. The pulse-to-next-pulse edge matters for offsets on a seen rhythm (worse on 15 of 15 without it) and for timing in generation.
- **One weight matrix per edge type** (relational message passing, as in an R-GCN): sharing one matrix across the three edge types is worse on every take for strikes. The network has to know whether a neighbour is earlier in time, at the same moment, or one cycle back.
- **Depth**: one layer is clearly worse (every take, strikes); 2 layers lose on offsets; 3 and 4 layers are close; 6 layers lose on intensities. Width 32 is slightly worse on strikes, width 128 (219 k) worse on intensities.
- **Aggregation**: the mean is the best choice. Sum is worse (12 of 15 takes for strikes on a seen rhythm, p = 0.010); max ties except on intensities for a never-heard rhythm; attention brings nothing on a seen rhythm and is worse on a never-heard one (13 of 15 takes for strikes, p = 0.004).
- **The same-pulse edge (hearing the other drums) does not help prediction**: without it the network scores as well on strikes and offsets, even on a rhythm never heard, because the soloist's own last three cycles already tell which rhythm it is in. It matters in generation, where the past is the model's own: without the accompaniment the generated soloist's timing on a never-heard rhythm drifts further from the real one (closer on only 4 of 15 takes, p = 0.03) and its feel is less stable from one half of the take to the other.

### Generated solos

![Repetition of figures and timing coherence of the generated soloists](docs/figures/study_generation.png)

Every model improvises the soloist of each held-out take over the real accompaniment, at temperature 1. None phrases like a real soloist yet: real soloists come back to a figure they already played in 64 % of their cycles, the networks in 31 to 38 %. The MLP is the least coherent (18 %, and successive offsets barely correlated, 0.29 against 0.56 for real soloists). The transformers, weaker in prediction, are slightly closer on these phrase-level measures (significantly only the 181 k one, for repetition), mostly by returning to older stock figures.

Why the best predictor does not phrase best ([`experiments/study/repetition.py`](experiments/study/repetition.py)):

![Repetition of figures, real and generated](docs/figures/study_repetition.png)

- Pulse by pulse the GNN copies the previous cycle at the right rate (79 %, real 77 %), but only 11 % of its cycles repeat the previous one exactly (real 26 %): it plays near-repetitions, one or two strokes off a recent figure.
- A real soloist decides on whole figures: having copied every earlier pulse of the cycle, it copies the next one with probability 0.88, after a change only 0.65. The GNN copies with 0.81 and 0.77, almost regardless. Scored pulse by pulse, the training loss gains little from learning that link.
- It is not drift and not temperature ([`experiments/study/repeat_probe.py`](experiments/study/repeat_probe.py), [`results/study_repeat_probe.json`](results/study_repeat_probe.json), 15 takes): drawn from the real past, the GNN repeats even less (8 % of cycles); at temperature 0.6 it repeats 40 % of cycles but by freezing (90 % of pulses copied). With the real past it gives a repeat of the previous figure 13 % on average where the soloist repeats 26 % of the time; it does tell repeats apart (32 % on real repeats, 6.5 % on the others) but spreads that doubt over twelve pulses. The fix belongs to generation: decide at the level of the cycle (repeat, return, vary), then fill in the details.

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
| [`experiments/study/`](experiments/study/), [`slurm/`](slurm/) | The study runner and summary, echo tables, repetition analysis and probes, figures; cluster job array |
| [`docs/report/djembe_report.pdf`](docs/report/djembe_report.pdf) | The full report: every step explained, and a critique of each choice |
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
