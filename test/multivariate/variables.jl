using OptimizationVariableInterface: OptimizationVariableInterface
using StaticArrays: SVector
using ForwardDiff: ForwardDiff

# An angle on the circle: one tangent coordinate, a step wraps the angle to [0, 2π)
struct CircleAngle{T<:Real}
    theta::T
end
OptimizationVariableInterface.nvars(::CircleAngle) = 1
OptimizationVariableInterface.update(a::CircleAngle, step, start = 1) =
    CircleAngle(mod2pi(a.theta + step[start]))

# A point on the unit sphere in R³, stored as a unit vector, with two tangent coordinates in
# a basis of the tangent plane at the point. A step is retracted by normalization.
struct SpherePoint{T<:Real}
    p::SVector{3,T}
end
function tangent_basis(p)
    a = abs(p[1]) < 0.9 ? SVector(1.0, 0.0, 0.0) : SVector(0.0, 1.0, 0.0)
    b1 = normalize(a - dot(a, p) * p)
    return b1, cross(p, b1)
end
OptimizationVariableInterface.nvars(::SpherePoint) = 2
function OptimizationVariableInterface.update(x::SpherePoint, step, start = 1)
    b1, b2 = tangent_basis(x.p)
    return SpherePoint(normalize(x.p + step[start] * b1 + step[start+1] * b2))
end

@testset "Variables that are not arrays of numbers" begin
    newton_methods = (Newton(), NewtonTrustRegion())
    ad = Optim.ADTypes.AutoForwardDiff()

    # f(θ) = 1 - cos(θ - 1), minimized at θ = 1
    fangle(a) = 1 - cos(a.theta - 1)
    gangle!(G, a) = (G[1] = sin(a.theta - 1); G)
    hangle!(H, a) = (H[1, 1] = cos(a.theta - 1); H)

    @testset "a custom variable, $(summary(method))" for method in newton_methods
        res = optimize(fangle, gangle!, hangle!, CircleAngle(0.2), method)
        @test Optim.converged(res)
        @test Optim.minimizer(res) isa CircleAngle{Float64}
        @test Optim.minimizer(res).theta ≈ 1 atol = 1e-8
        @test Optim.minimum(res) ≈ 0 atol = 1e-14
        @test Optim.f_calls(res) > 0 && Optim.g_calls(res) > 0 && Optim.h_calls(res) > 0
        # The step wraps: from just below 2π the minimizer is reached across the wrap
        res = optimize(fangle, gangle!, hangle!, CircleAngle(2π - 0.5), method)
        @test Optim.minimizer(res).theta ≈ 1 atol = 1e-8
    end

    @testset "automatic differentiation, $(summary(method))" for method in newton_methods
        res = optimize(fangle, CircleAngle(0.2), method; autodiff = ad)
        @test Optim.converged(res)
        @test Optim.minimizer(res).theta ≈ 1 atol = 1e-8
    end

    @testset "a curved manifold, $(summary(method))" for method in newton_methods
        # The point on the sphere nearest to a direction c: minimize -c ⋅ p
        c = normalize(SVector(1.0, 2.0, -2.0))
        fsphere(x) = -dot(c, x.p)
        res = optimize(fsphere, SpherePoint(SVector(0.0, 0.0, 1.0)), method; autodiff = ad)
        @test Optim.converged(res)
        @test Optim.minimizer(res).p ≈ c atol = 1e-8
    end

    @testset "a tuple of blocks, $(summary(method))" for method in newton_methods
        # Minimized at (1, (2, -1))
        ftuple(x) = (x[1] - 1)^2 + sum(abs2, x[2] .- SVector(2.0, -1.0)) + (x[1] - 1)^2 * x[2][1]^2
        res = optimize(ftuple, (0.0, SVector(0.0, 0.0)), method; autodiff = ad)
        @test Optim.converged(res)
        x = Optim.minimizer(res)
        @test x isa Tuple{Float64,SVector{2,Float64}}
        @test x[1] ≈ 1 atol = 1e-6
        @test x[2] ≈ SVector(2.0, -1.0) atol = 1e-6
    end

    @testset "a vector of variables, updated in place, $(summary(method))" for method in newton_methods
        fvector(v) = sum(1 - cos(a.theta - i) for (i, a) in enumerate(v))
        gvector!(G, v) = (for (i, a) in enumerate(v); G[i] = sin(a.theta - i); end; G)
        hvector!(H, v) = (fill!(H, 0); for (i, a) in enumerate(v); H[i, i] = cos(a.theta - i); end; H)
        x0 = [CircleAngle(0.1), CircleAngle(2.5)]
        res = optimize(fvector, gvector!, hvector!, x0, method)
        @test Optim.converged(res)
        @test [a.theta for a in Optim.minimizer(res)] ≈ [1.0, 2.0] atol = 1e-8
        @test [a.theta for a in x0] == [0.1, 2.5]  # the initial point is not modified
    end

    @testset "the tangent step is the change in x" begin
        res = optimize(fangle, gangle!, hangle!, CircleAngle(0.2), Newton(),
            Optim.Options(x_abstol = 1e-6, g_abstol = 0.0, f_abstol = 0.0, f_reltol = 0.0))
        @test Optim.converged(res)
        @test Optim.x_converged(res)
        @test Optim.x_abschange(res) ≤ 1e-6
        @test isnan(Optim.x_relchange(res))
    end

    @testset "trace" begin
        res = optimize(fangle, gangle!, hangle!, CircleAngle(0.2), Newton(),
            Optim.Options(store_trace = true, extended_trace = true))
        @test Optim.x_trace(res)[1] == CircleAngle(0.2)
        @test last(Optim.x_trace(res)) == Optim.minimizer(res)
    end

    @testset "rejected up front" begin
        @test_throws ArgumentError optimize(fangle, gangle!, CircleAngle(0.2), LBFGS())
        @test_throws ArgumentError optimize(fangle, gangle!, CircleAngle(0.2), Newton())
        @test_throws ArgumentError optimize(fangle, CircleAngle(0.2), LBFGS())
        @test_throws ArgumentError optimize(fangle, CircleAngle(0.2), NelderMead())
        @test_throws ArgumentError optimize(fangle, CircleAngle(0.2), Optim.KrylovTrustRegion(); autodiff = ad)
        @test_throws ArgumentError optimize(fangle, gangle!, hangle!, CircleAngle(0.2),
            Newton(alphaguess = LineSearches.InitialHagerZhang()))
        @test_throws ArgumentError optimize(fangle, gangle!, hangle!, CircleAngle(0.2), Newton(),
            Optim.Options(x_reltol = 1e-8))
        @test_throws ArgumentError optimize(fangle, gangle!, hangle!, CircleAngle(0.2), Newton();
            inplace = false)
    end

    @testset "arrays of numbers keep their own path" begin
        # With the extension loaded, an array of numbers gives the same result as before
        frosen(x) = (1 - x[1])^2 + 100 * (x[2] - x[1]^2)^2
        res = optimize(frosen, [-1.2, 1.0], Newton(); autodiff = ad)
        @test Optim.minimizer(res) ≈ [1.0, 1.0]
        @test res.initial_x == [-1.2, 1.0]
    end
end
