# Archive: the explorations before the study

Everything here led to the study in the main folders, but is no longer part of it. The code is kept for reading; it imports modules that now live in `archive/djembe/`, so to run it, check out the tag where it last ran:

```bash
git checkout v0.3-exploration
```

| Folder | What it was | Main result |
| :-- | :-- | :-- |
| `experiments/recognition/` | Recognising the piece from short windows (random forest, logistic regression, 1D CNN), tempo controls | Piece recognised from jembe timing alone, pattern masked: balanced accuracy 0.86 over 4 cycles |
| `experiments/symmetry/` | Is the feel the same on the four beats of a cycle? | Beats differ by 1 to 2 ms against a feel of 3 to 20 ms |
| `experiments/baselines/` | Reference models B1 (per position) and B2 (Markov) on all drums | B2: offsets -0.900 nats |
| `experiments/gnn/` | Humanizing a cycle (offsets of a cycle whose strikes are known), symmetric graph networks, data-efficiency curve | Graph network with helix edge beats B2 on 13 of 15 takes; built-in beat or cycle symmetry never helps |
| `experiments/generation/` | Generating the whole ensemble (J5), then the soloist only (J5b) | Independent strikes mix figures; the soloist drawn pulse by pulse phrases closer to a real one than Markov |
| `experiments/j6/` | First comparison of the graph network with transformers, seen and unseen rhythms | Superseded by `experiments/study/` (same graph network and transformers, plus the MLP and the design study) |
| `experiments/live/`, `djembe/live.py`, `djembe/onsets.py` | Live prototype: stroke detection from an audio stream, Kalman grid tracker, causal soloist | Next stroke predicted 100 ms ahead within 8 ms (median); the causal soloist costs about 1 % |
| `experiments/j7/`, `djembe/solo_mem.py` | Memory of the soloist's own figures and a groove encoder | No gain |
| `experiments/j8/`, `djembe/planner.py` | Two-stage soloist: a planner picks a base figure among those already played, the graph network plays the cycle | Not run on the cluster |
| `experiments/strokes/`, `djembe/backing.py` | Listening pages for stroke labels, renders over the corpus' own microphones (local only) | |
| `docs/` | The README results and detailed findings of that stage, with their figures | |
| `results/` | One JSON per run of those experiments (numbers only) | |
| `slurm/`, `colab/` | Job arrays and the Colab notebook of those experiments | |
