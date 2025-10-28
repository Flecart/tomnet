# ToMnet minimal implementation

The reference paper is [ToMNet](https://arxiv.org/abs/1802.07740)

This folder contains a minimal, runnable implementation of the core results:
- Random agents in 11x11 gridworlds (Dirichlet action priors)
- Goal-directed value-iteration agents with object preferences
- ToMnet observer (character net, mental net, prediction net) in PyTorch

Quickstart (uv):

```bash
# from /home/angeloh/Desktop/work/tomnet/code
uv venv
. .venv/bin/activate
uv pip install -e .
# Or: uv sync

# Run all experiments (will create outputs/)
python -m tomnet.run_all
```

