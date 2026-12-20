# Variables that are not arrays

`Newton` and `NewtonTrustRegion` can minimize over a variable that is not an array of numbers:
a rotation, a point on a sphere, an angle that wraps, a tuple of blocks of different types, a
vector of such blocks, or any type of your own. The variable is defined through
[OptimizationVariableInterface.jl](https://github.com/ojwoodford/OptimizationVariableInterface.jl),
which is loaded alongside Optim to enable this.

Each variable `x` has a tangent space with `nvars(x)` coordinates. A step `δ` is a vector of
those coordinates, and `update(x, δ)` is the variable moved along it. Gradients and Hessians
are taken with respect to the step, at a zero step: the gradient is
``\partial f(\mathrm{update}(x, \delta)) / \partial \delta`` at ``\delta = 0``, a vector of
length `nvars(x)`, and the Hessian is the `nvars(x)` × `nvars(x)` matrix of second derivatives.

## How-to

An angle on the circle has one tangent coordinate, and a step wraps it to ``[0, 2\pi)``:

```julia
using Optim, OptimizationVariableInterface
import OptimizationVariableInterface: nvars, update

struct CircleAngle{T<:Real}
    theta::T
end
nvars(::CircleAngle) = 1
update(a::CircleAngle, step, start = 1) = CircleAngle(mod2pi(a.theta + step[start]))

f(a) = 1 - cos(a.theta - 1)
g!(G, a) = (G[1] = sin(a.theta - 1); G)    # derivative with respect to the step
h!(H, a) = (H[1, 1] = cos(a.theta - 1); H)

res = optimize(f, g!, h!, CircleAngle(0.2), Newton())
Optim.minimizer(res)    # CircleAngle(1.0)
```

With `f` alone, the gradient and Hessian are computed by automatic differentiation of
`δ ↦ f(update(x, δ))` at `δ = 0`, which needs `update` to accept a step of dual numbers:

```julia
using ADTypes: AutoForwardDiff
res = optimize(f, CircleAngle(0.2), NewtonTrustRegion(); autodiff = AutoForwardDiff())
```

The minimizer has the type of the initial point. A variable that is updated in place (such as
a `Vector` of blocks) is copied first, so the initial point is not modified.

## What differs from arrays

- An array of numbers keeps Optim's usual behaviour, whether OptimizationVariableInterface is
  loaded or not.
- `x_abstol` applies to the largest coordinate of the last tangent step. `x_reltol` has no
  meaning without a norm on the variable, and is an error; `Optim.x_relchange` is `NaN`.
- The line search of `Newton` runs along the tangent step. Its slope at a trial point is the
  gradient there dotted with the search direction, as for [Manifold optimization](@ref).
  `InitialHagerZhang` is not supported.
- The objective is evaluated each time it is asked for; nothing is cached.
- Other solvers, `inplace = false`, and a gradient without a Hessian are errors.
