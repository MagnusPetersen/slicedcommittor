# From projected samples to the committor

The committor $q(x)$ is the probability of reaching $B$ before $A$ from $x$.
For a reversible diffusion with equilibrium density $\pi$ and diffusion
tensor $D$, the committor minimises

$$
E[q] = \langle \nabla q^\top D \nabla q \rangle_\pi
$$

subject to $q|_A=0$ and $q|_B=1$. Multiplying $D$ by a constant leaves
the minimiser unchanged. Its shape still matters. The library uses the
identity by default and accepts a constant `feature_metric`. Replacing a
position-dependent tensor by its average is an approximation.

## Solve along slices

Draw unit directions $\theta_j$ and project each configuration $x_i$ to
$s_{ij}=\theta_j^\top x_i$. The default is uniform sampling on the sphere.
The molecular preset uses a cone around a Fisher discriminant axis.

On each slice, histogram the projected samples. Let $\rho$ denote the
resulting density and $\rho_A,\rho_B$ the projected densities of the
labelled states. The one-dimensional profile minimises

$$
\int \rho(s) q_j'(s)^2\,ds
+ \kappa \int \left[\rho_A(s)q_j(s)^2+\rho_B(s)(1-q_j(s))^2\right]\,ds.
$$

A tridiagonal solve gives $q_j$ at the bin centres. Where the projected
states overlap, a function of $s$ alone cannot satisfy both boundary
conditions. The weighted sum of profiles is a trial function,

$$
\bar q(x) = c + \sum_j w_j q_j(\theta_j^\top x).
$$

## Choose the weights

Write $a_j$ and $b_j$ for the means of $q_j$ on frames in $A$ and $B$.
The constraint $(b-a)^\top w=1$ fixes the difference of the two means.
Choosing $c=-a^\top w$ sets the first mean to zero. Individual values
within the states can still vary.

The Gram matrix $G$ gives the trial energy $w^\top G w$. Its entries are

$$
G_{jk} = (\theta_j^\top D\theta_k)
\sum_i W_i q_j'(s_{ij})q_k'(s_{ik}).
$$

The normalised frame weights $W_i$ also enter the slice histograms.
The empirical basin constraints use plain averages over labelled frames.

Finite sampling makes some linear combinations of slices unreliable.
The half-set filter estimates their reliability by splitting each run
into contiguous blocks within each basin and the transition region.
It builds two Gram matrices from alternating blocks. In the eigenbasis
of their mean, it compares groups of rows of the two matrices. Poor
agreement increases the penalty on that group. See the
[filter settings](settings.md) for the diagnostic outputs.

With $\widetilde G$ denoting the regularised matrix, the solution is

$$
w=\frac{\widetilde G^{-1}(b-a)}
{(b-a)^\top\widetilde G^{-1}(b-a)}.
$$

`model.trial(x)` evaluates $\bar q(x)$ before any clipping.

## Fit the spacing of the levels

`fit` also minimises the energy over piecewise linear functions $f$ of
$\bar q$. Each bin of $\bar q$ contributes a ramp that rises from zero
to one across that bin. Let $g_i$ be the difference of the ramp's two
basin means and $G_i$ its energy. The ramps have disjoint gradient
support, so their Gram matrix is diagonal. The height increments are

$$
\Delta f_i = \hat\nu\,g_i/G_i,\qquad
\hat\nu=\left(\sum_{i:G_i>0}g_i^2/G_i\right)^{-1}.
$$

The implementation keeps the map flat in bins with zero gradient energy.
An additive shift sets its mean on $A$ to zero. The resulting knots are
stored as `model.edges` and `model.heights`. Prediction evaluates
$f(\bar q(x))$ with these fixed knots. The function is constant outside
the fitted range.

`model.variational_flux` gives $\hat\nu$ in the metric used for the fit.
To calculate physical rates, supply the time scale and account for the
starting populations. The [rates guide](rates.md) explains how the
chignolin calculation evaluates the energy with local gradients.
