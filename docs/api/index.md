# API reference

Start with [`fit` and `molecular_settings`](committor.md). The resulting
`Committor` evaluates new samples, exposes the unclipped trial function
and reports the variational flux.

Use the lower-level functions for diagnostics or alternative rate
estimators. The rate tools are available from `sliced_committor.rates`.
The umbrella workflow lives in `sliced_committor.umbrella` and loads
its optional dependencies on demand. Existing top-level imports remain
available.

```{toctree}
:maxdepth: 1

committor
weights
directions
metric
rates
umbrella
```
