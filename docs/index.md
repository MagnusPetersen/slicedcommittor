# sliced-committor

Estimate the probability of reaching one state before another from
equilibrium samples. The fitted committor is a differentiable JAX
function of a configuration.

```python
import jax
from sliced_committor import fit

jax.config.update("jax_enable_x64", True)
model = fit(samples, in_A=in_A, in_B=in_B)
predictions = model(points)
```

Start with the [quickstart](quickstart.md). The [theory](theory.md)
explains the one-dimensional solves, the weighted sum and the final
level map. For a biased ensemble, see [umbrella sampling](umbrella.md).
For a physical time scale, see [rates](rates.md).

```{toctree}
:maxdepth: 2
:caption: Contents

quickstart
theory
settings
rates
umbrella
design_decisions
reproducibility
api/index
changelog
```
