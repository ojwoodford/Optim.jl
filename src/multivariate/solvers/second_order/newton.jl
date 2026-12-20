struct Newton{IL,L} <: SecondOrderOptimizer
    alphaguess!::IL
    linesearch!::L
end

"""
# Newton
## Constructor
```julia
Newton(; alphaguess = LineSearches.InitialStatic(),
linesearch = LineSearches.HagerZhang())
```

## Description
The `Newton` method implements Newton's method for optimizing a function. We use
a special factorization from the package `PositiveFactorizations.jl` to ensure
that each search direction is a direction of descent. See Wright and Nocedal and
Wright (ch. 6, 1999) for a discussion of Newton's method in practice.

The initial point may also be a variable that is not an array of numbers (a rotation, a point
on a sphere, a tuple of blocks, a type of your own), defined through
OptimizationVariableInterface.jl; see "Variables that are not arrays" in the manual.

## References
 - Nocedal, J. and S. J. Wright (1999), Numerical optimization. Springer Science 35.67-68: 7.
"""
function Newton(;
    alphaguess = LineSearches.InitialStatic(), # Good default for Newton
    linesearch = LineSearches.HagerZhang(),
)    # Good default for Newton
    Newton(_alphaguess(alphaguess), linesearch)
end

Base.summary(io::IO, ::Newton) = print(io, "Newton's Method")

# `Tx` is the type of the variable, `Tv` of a tangent vector (the same array type when
# the variable is an array of numbers; see variables.jl)
mutable struct NewtonState{Tx,Tv,Tg,TH,T,F<:Cholesky} <: AbstractOptimizerState
    x::Tx
    g_x::Tg
    H_x::TH
    f_x::T
    x_previous::Tx
    f_x_previous::T
    F::F
    s::Tv
    # Trial iterate produced by update_state! / update_fgh!. Committed to
    # state.x / state.g_x / state.H_x / state.f_x by accept_step! once validated.
    x_candidate::Tx
    g_candidate::Tg
    H_candidate::TH
    f_candidate::T
    # Line search: the accepted point, or the accepted tangent step if x is not an array of numbers
    x_ls::Tv
    alpha::T
end

function initial_state(method::Newton, options, d, x0)
    f_x, g_x, H_x = NLSolversBase.value_gradient_hessian!(d, x0)

    NewtonState(
        copy_variable(x0), # Maintain current state in state.x
        copy(g_x), # Maintain current gradient in state.g_x
        copy(H_x), # Maintain current Hessian in state.H_x
        f_x, # Maintain current f in state.f_x
        previous_variable(x0), # Maintain previous state in state.x_previous
        oftype(f_x, NaN), # Store previous f in state.f_x_previous
        Cholesky(similar(H_x, 0, 0), :U, 0),
        tangent_buffer(x0, g_x), # Maintain current search direction in state.s
        isflatvariable(x0) ? fill!(similar(x0), NaN) : copy_variable(x0), # Trial iterate in state.x_candidate
        fill!(similar(g_x), NaN), # Trial gradient in state.g_candidate
        similar(H_x), # Trial Hessian in state.H_candidate
        oftype(f_x, NaN), # Trial f value in state.f_candidate
        tangent_buffer(x0, g_x), # Buffer of x for line search in state.x_ls
        isflatvariable(x0) ? real(oneunit(eltype(x0))) : oneunit(f_x), # Keep track of step size in state.alpha
    )
end

function update_state!(d, state::NewtonState, method::Newton)
    # Search direction is always the negative gradient divided by
    # a matrix encoding the absolute values of the curvatures
    # represented by H. It deviates from the usual "add a scaled
    # identity matrix" version of the modified Newton method. More
    # information can be found in the discussion at issue #153.

    if state.H_x isa AbstractSparseMatrix
        state.s .= .-(state.H_x \ convert(Vector, state.g_x))
    else
        state.F = cholesky!(Positive, state.H_x)
        if state.g_x isa Array
            # is this actually StridedArray?
            ldiv!(state.s, state.F, state.g_x)
            state.s .= .-state.s
        else
            # not Array, we can't do inplace ldiv
            gv = Vector{eltype(state.g_x)}(undef, length(state.g_x))
            gv .= .-state.g_x
            copyto!(state.s, state.F \ gv)
        end
    end
    # Determine the distance of movement along the search line
    lssuccess = perform_linesearch!(state, method, d)

    # Propose trial iterate (do NOT mutate state.x; accept_step! commits)
    propose_linesearch_point!(state)
    return !lssuccess # break on linesearch error
end

function update_fgh!(d, state::NewtonState, method::Newton)
    f_c, g_c, H_c = NLSolversBase.value_gradient_hessian!(d, state.x_candidate)
    state.f_candidate = f_c
    copyto!(state.g_candidate, g_c)
    copyto!(state.H_candidate, H_c)
    return nothing
end

function accept_step!(d, state::NewtonState, method::Newton, options)
    if !isfinite(state.f_candidate) ||
       !all(isfinite, state.g_candidate) ||
       !all(isfinite, state.H_candidate) ||
       !all(isfinite, isflatvariable(state.x) ? state.x_candidate : state.x_ls)
        return false
    end
    if isflatvariable(state.x)
        copyto!(state.x, state.x_candidate)
    else
        state.x = sync_variable!(state.x, state.x_candidate)
    end
    copyto!(state.g_x, state.g_candidate)
    copyto!(state.H_x, state.H_candidate)
    state.f_x = state.f_candidate
    return true
end

x_abschange(state::NewtonState) =
    isflatvariable(state.x) ? x_abschange(state.x, state.x_previous) : variable_abschange(state.x_ls)
x_relchange(state::NewtonState) =
    isflatvariable(state.x) ? x_relchange(state.x, state.x_previous) : oftype(state.f_x, NaN)
assess_convergence(state::NewtonState, d, options::Options) =
    isflatvariable(state.x) ? invoke(assess_convergence, Tuple{AbstractOptimizerState,Any,Options}, state, d, options) :
    assess_variable_convergence(state, options)

function trace!(tr, d, state::NewtonState, iteration::Integer, ::Newton, options::Options, curr_time = time())
    dt = Dict()
    dt["time"] = curr_time
    if options.extended_trace
        dt["x"] = copy_variable(state.x)
        dt["g(x)"] = copy(state.g_x)
        dt["h(x)"] = copy(state.H_x)
        dt["Current step size"] = state.alpha
    end
    update!(
        tr,
        iteration,
        state.f_x,
        g_residual(state),
        dt,
        options.store_trace,
        options.show_trace,
        options.show_every,
    )
end
