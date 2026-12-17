
## train and serialize reversible byte BPE

Each pass counts adjacent pairs including overlaps, then replaces disjoint occurrences of the most frequent repeated pair. Training stops when no pair repeats. The example reports UTF-8 bytes per token, a sequence length ratio that excludes model and storage costs. Load only trusted merge tables since expansion can grow exponentially.

Run with Python 3.10+ from the repository root.

~~~sh
python -c "from bpe import BPE; s='banana '*12; m=BPE.train(s,5); print(len(s.encode())/len(m.encode(s)))"
python -m unittest
~~~
