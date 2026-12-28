# The committor

## Fit and evaluate

```{eval-rst}
.. autofunction:: sliced_committor.fit

.. autofunction:: sliced_committor.molecular_settings

.. autoclass:: sliced_committor.FitSettings
   :no-members:

.. autoclass:: sliced_committor.Committor
   :no-members:
```

## Trial function and diagnostics

These functions expose the weighted sum of slices and the full basis.
Existing imports of the version 1.0 functions remain supported.

```{eval-rst}
.. automodule:: sliced_committor.core.committor
   :members:
      fit_committor,
      build_committor,
      committor_gradient,
      rescale_transition,
      CommittorFit

.. automodule:: sliced_committor.core.solver
   :members:
      compute_sliced_committor,
      SlicedCommittorResult
```
