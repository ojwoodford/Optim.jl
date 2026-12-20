# Optimization variables that are not arrays of numbers.
#
# A solver normally iterates on an array of numbers `x`, and its steps, gradients and
# Hessians are arrays of the same size. Some variables are not arrays of numbers: a
# rotation, a point on a sphere, a tuple of blocks, a custom type. Such a variable has a
# tangent space of its own, with `tangent_length(x)` coordinates. A step is a vector of
# those coordinates, applied by `step_variable!`; gradients and Hessians are taken with
# respect to them, at a zero step. A package extension gives these functions their methods
# for such variables (OptimOVIExt, for the variables of OptimizationVariableInterface.jl).
#
# Arrays of numbers keep the solvers' existing code: for them a step is added to `x`.
# Only `Newton` and `NewtonTrustRegion` accept other variables.

const FlatVariable = AbstractArray{<:Number}

isflatvariable(x) = x isa FlatVariable

#     tangent_length(x) -> Int
#
# The number of coordinates of a step from the variable `x`.
function tangent_length end
tangent_length(x::FlatVariable) = length(x)

#     step_variable!(to, from, step) -> to
#
# The variable `from` moved along the tangent `step`, written into `to` where the variable is
# updated in place. Always use the return value.
function step_variable! end
step_variable!(to::FlatVariable, from::FlatVariable, step) = (to .= from .+ step)

#     step_variable(from, step)
#
# The variable `from` moved along the tangent `step`, as a new value. Used to differentiate
# through the step, where `step` may hold dual numbers.
function step_variable end
step_variable(from::FlatVariable, step) = from .+ step

#     copy_variable(x)
#
# A variable equal to `x` that does not share storage with it.
function copy_variable end
copy_variable(x::FlatVariable) = copy(x)

#     sync_variable!(to, from) -> to
#
# `from` copied into `to` where the variable is updated in place. Always use the return value.
function sync_variable! end
sync_variable!(to::FlatVariable, from::FlatVariable) = copyto!(to, from)

# The package extension that defines the functions above for other variables
const VARIABLE_EXTENSION = :OptimOVIExt

const VARIABLE_METHODS = (:Newton, :NewtonTrustRegion)

function check_variable_problem(x0, method, options, inplace::Bool)
    if !inplace
        throw(ArgumentError(
            "inplace = false is not supported for an initial point that is not an array of numbers",
        ))
    end
    if !(method isa Union{Newton,NewtonTrustRegion})
        throw(ArgumentError(LazyString(
            "an initial point of type ", typeof(x0), ", which is not an array of numbers, ",
            "is supported by ", join(VARIABLE_METHODS, " and "), " only, not by ", summary(method),
        )))
    end
    if method isa Newton && method.alphaguess! isa LineSearches.InitialHagerZhang
        throw(ArgumentError(
            "InitialHagerZhang is not supported for an initial point that is not an array of numbers",
        ))
    end
    if Base.get_extension(@__MODULE__, VARIABLE_EXTENSION) === nothing
        throw(ArgumentError(LazyString(
            "an initial point of type ", typeof(x0), " is not an array of numbers; ",
            "to optimize other variables, load OptimizationVariableInterface.jl",
        )))
    end
    if !iszero(options.x_reltol)
        throw(ArgumentError(
            "x_reltol is not supported for an initial point that is not an array of numbers; use x_abstol",
        ))
    end
    return nothing
end

#     VariableObjective(f, g!, h!, x0)
#     VariableObjective(f, x0, autodiff)
#
# The objective `f(x)` of a variable `x` that is not an array of numbers, with its gradient and
# Hessian in the coordinates of the tangent space of `x`: `g!(G, x)` writes `∂f(step(x, δ))/∂δ`
# at `δ = 0` into the vector `G`, of length `tangent_length(x)`, and `h!(H, x)` writes the
# second derivative into the matrix `H`. With only `f`, both are computed by `autodiff`,
# differentiating `δ ↦ f(step_variable(x, δ))` at `δ = 0`.
#
# Nothing is cached: each call evaluates.
mutable struct VariableObjective{TF,TG,TH,TA,X,T} <: AbstractObjective
    const f::TF
    const g!::TG
    const h!::TH
    const ad::TA        # differentiates through the step when g! and h! are not given
    const anchor::Base.RefValue{X}
    const DF::Vector{T}
    const H::Matrix{T}
    F::T
    f_calls::Int
    df_calls::Int
    h_calls::Int
end

function VariableObjective(f, g!, h!, x0)
    F = f(x0)
    T = float(typeof(F))
    n = tangent_length(x0)
    return VariableObjective(
        f, g!, h!, nothing, Ref(x0), fill(T(NaN), n), fill(T(NaN), n, n), T(F), 1, 0, 0,
    )
end
function VariableObjective(f, x0, autodiff::ADTypes.AbstractADType)
    anchor = Ref(x0)
    F = f(x0)
    T = float(typeof(F))
    n = tangent_length(x0)
    ad = TwiceDifferentiable(δ -> f(step_variable(anchor[], δ)), zeros(T, n); autodiff)
    return VariableObjective(
        f, nothing, nothing, ad, anchor, fill(T(NaN), n), fill(T(NaN), n, n), T(F), 1, 0, 0,
    )
end

_zero_step(obj::VariableObjective) = zero(obj.DF)

function NLSolversBase.value!(obj::VariableObjective, x)
    obj.f_calls += 1
    return obj.F = obj.f(x)
end
NLSolversBase.value(obj::VariableObjective, x) = NLSolversBase.value!(obj, x)

function _gradient!(obj::VariableObjective{<:Any,<:Any,<:Any,Nothing}, x)
    obj.g!(obj.DF, x)
    return obj.DF
end
function _gradient!(obj::VariableObjective, x)
    obj.anchor[] = x
    copyto!(obj.DF, NLSolversBase.gradient!!(obj.ad, _zero_step(obj)))
    return obj.DF
end
function _hessian!(obj::VariableObjective{<:Any,<:Any,<:Any,Nothing}, x)
    obj.h!(obj.H, x)
    return obj.H
end
function _hessian!(obj::VariableObjective, x)
    obj.anchor[] = x
    copyto!(obj.H, NLSolversBase.hessian!!(obj.ad, _zero_step(obj)))
    return obj.H
end

function NLSolversBase.gradient!(obj::VariableObjective, x)
    obj.df_calls += 1
    return _gradient!(obj, x)
end
function NLSolversBase.hessian!(obj::VariableObjective, x)
    obj.h_calls += 1
    return _hessian!(obj, x)
end
function NLSolversBase.value_gradient!(obj::VariableObjective, x)
    return NLSolversBase.value!(obj, x), NLSolversBase.gradient!(obj, x)
end
function NLSolversBase.gradient_hessian!(obj::VariableObjective, x)
    return NLSolversBase.gradient!(obj, x), NLSolversBase.hessian!(obj, x)
end
function NLSolversBase.value_gradient_hessian!(obj::VariableObjective, x)
    return NLSolversBase.value!(obj, x), NLSolversBase.gradient!(obj, x), NLSolversBase.hessian!(obj, x)
end

NLSolversBase.f_calls(obj::VariableObjective) = obj.f_calls
NLSolversBase.g_calls(obj::VariableObjective) = obj.df_calls
NLSolversBase.jvp_calls(::VariableObjective) = 0
NLSolversBase.h_calls(obj::VariableObjective) = obj.h_calls
NLSolversBase.hvp_calls(::VariableObjective) = 0

#     TangentLineObjective(d, x, scratch)
#
# The objective `d` along a line in the tangent space of the variable `x`: evaluated at the
# tangent vector `δ`, it is `d` at `x` moved along `δ`, computed in `scratch` where the variable
# is updated in place. A line search runs on it from `δ = 0`. The slope along `v` is the tangent
# gradient at the moved point dotted with `v`, which leaves out the derivative of the step itself
# away from `δ = 0` (as `ManifoldObjective` leaves out that of the retraction).
struct TangentLineObjective{D,X} <: AbstractObjective
    d::D
    x::X
    scratch::X
end

_moved(obj::TangentLineObjective, δ) = step_variable!(obj.scratch, obj.x, δ)

NLSolversBase.value!(obj::TangentLineObjective, δ) = NLSolversBase.value!(obj.d, _moved(obj, δ))
function NLSolversBase.value_jvp!(obj::TangentLineObjective, δ, v)
    f_x, g_x = NLSolversBase.value_gradient!(obj.d, _moved(obj, δ))
    return f_x, real(dot(g_x, v))
end
NLSolversBase.jvp!(obj::TangentLineObjective, δ, v) = last(NLSolversBase.value_jvp!(obj, δ, v))

# Hooks for the line search, by the type of the variable

# The objective and the starting point that a line search runs on
linesearch_objective(d, state) = isflatvariable(state.x) ? d : TangentLineObjective(d, state.x, state.x_candidate)
linesearch_start(state) = isflatvariable(state.x) ? state.x : Zeros(state.x_ls)

# Whether the accepted step moves the variable
linesearch_moved_x(state) =
    isflatvariable(state.x) ? state.x_ls != state.x : any(!iszero, state.x_ls)

# The point the line search accepted, proposed as the candidate
function propose_linesearch_point!(state)
    if isflatvariable(state.x)
        copyto!(state.x_candidate, state.x_ls)
    else
        state.x_candidate = step_variable!(state.x_candidate, state.x, state.x_ls)
    end
    return nothing
end

# state.x_previous = state.x
function store_previous_x!(state)
    if isflatvariable(state.x)
        copyto!(state.x_previous, state.x)
    else
        state.x_previous = sync_variable!(state.x_previous, state.x)
    end
    return nothing
end

# Buffers for a solver's state, given the initial point and its gradient
tangent_buffer(x0, g_x) = isflatvariable(x0) ? fill!(similar(x0), NaN) : fill!(similar(g_x), NaN)
previous_variable(x0) = isflatvariable(x0) ? fill!(similar(x0), NaN) : copy_variable(x0)

# The change in x over the last accepted step, for a variable that is not an array of numbers
variable_abschange(step) = Base.maximum(abs, step) # Base.maximum !== maximum

# Convergence of a state whose variable is not an array of numbers: x_reltol is rejected
# before the solve, and the change in x is measured on the tangent step.
function assess_variable_convergence(state, options::Options)
    x_converged = x_abschange(state) ≤ options.x_abstol
    f_converged = f_abschange(state) ≤ options.f_abstol ||
        f_abschange(state) ≤ options.f_reltol * abs(state.f_x)
    f_increased = state.f_x > state.f_x_previous
    g_converged = g_residual(state) ≤ options.g_abstol
    return x_converged, f_converged, g_converged, f_increased
end

# optimize(f, x0, method, options) and optimize(f, g!, h!, x0, method, options), for an
# initial point that is not an array of numbers
function optimize_variable(method, x0, options, inplace::Bool, autodiff, f)
    check_variable_problem(x0, method, options, inplace)
    return optimize_variable_objective(VariableObjective(f, x0, autodiff), x0, method, options)
end
function optimize_variable(method, x0, options, inplace::Bool, autodiff, f, g!)
    check_variable_problem(x0, method, options, inplace)
    throw(ArgumentError(
        "for an initial point that is not an array of numbers, give f alone (differentiated by autodiff), or f, g! and h!",
    ))
end
function optimize_variable(method, x0, options, inplace::Bool, autodiff, f, g!, h!)
    check_variable_problem(x0, method, options, inplace)
    return optimize_variable_objective(VariableObjective(f, g!, h!, x0), x0, method, options)
end

optimize_variable_objective(d, x0, method, options) =
    optimize_loop(d, x0, method, options, initial_state(method, options, d, x0))
