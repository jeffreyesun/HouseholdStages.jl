using Test
using HouseholdStages

# Declared-dependency discovery (`src/sources/sources.jl`). A producer closure declares which axes
# it varies along by NAMING them as kwargs; `declared_names_env` reads its signature once — the declared
# names and the `env` switch — and refuses a multi-method, positional or slurping shape, and
# `declared_deps` checks those names against a layout and puts them in its order.
const HS = HouseholdStages
using .HouseholdStages: declared_names_env

layout = GriddedLayout(
    :income => Discrete([0.5, 1.0, 1.5]),
    :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]),
    :location => Discrete([:A, :B]),
)

# Discovery as the source path runs it: the wrapper reads the signature, the layout check orders it.
deps_of(f) = HS.declared_deps(HS.Source{:scalar}(f), layout)

@testset "closure deps — recovered in layout order, regardless of kwarg order" begin
    @test deps_of((; income, wealth) -> income + wealth) === (:income, :wealth)
    # Declared out of order — still sorted by layout position.
    @test deps_of((; wealth, income) -> 10income + wealth) === (:income, :wealth)
    @test deps_of((; location) -> location === :B) === (:location,)
    @test deps_of((;) -> 3.5) === ()                         # constant: no deps
end

@testset "closure env-dependence — the `env` kwarg is the switch" begin
    @test last(declared_names_env((; wealth, env) -> env.r * wealth)) === true
    @test last(declared_names_env((; wealth) -> 2wealth)) === false
    # `env` is not counted as a dep axis (it is the refresh switch, not a layout axis).
    @test deps_of((; wealth, env) -> env.r * wealth) === (:wealth,)
end

@testset "closure deps — reserved roles are dropped (per-entry convention)" begin
    # `:from`/`:to` are reserved endpoint roles, not stored deps.
    f = (; from, to, income) -> from + to + income
    @test HS.declared_deps(HS.Source{:scalar}(f), layout; reserved = (:from, :to)) === (:income,)
end

multimethod(x::Int; income) = income
multimethod(x::Float64; wealth) = wealth

@testset "closure deps — errors on unknown kwarg, slurp, and multi-method" begin
    @test_throws ErrorException deps_of((; incmoe) -> incmoe)              # typo
    @test_throws ErrorException deps_of((; wealth, kwargs...) -> wealth)    # slurp
    @test_throws ErrorException deps_of(multimethod)                        # two methods ⇒ deps unknowable
end
