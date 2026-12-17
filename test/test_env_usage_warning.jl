using Test
using Logging
using HouseholdStages
using HouseholdStages: check_env_read_if_declared, Source

# The declared-but-unread `env` diagnostic. Declaring `env` is what marks a source env-dependent
# (`test_refill_policy.jl` pins that classification), so a closure that declares it without reading
# it pays a refill per sweep for a value that never moves. The check reads the closure's lowered
# code and never runs it. It NEVER changes the classification, and it must not fire on a closure
# that does read `env` — a spurious warning on correct code is the failure mode worth guarding.
#
# Every closure below is built inside a function, which is where a model writes them: a closure
# defined at module top level names its body with a `GlobalRef`, one defined anywhere else carries
# the body as a field of the shim, and the two shapes are read differently.

const WARN_LAYOUT = GriddedLayout(:wealth => GriddedContinuous(collect(0.0:1.0:10.0)),
                                  :income => Discrete([0.6, 1.0, 1.4]))

# A read mentions `env`'s slot however it is written, so each of these must go unreported.
function _reading_closures()
    prices = [1.0, 2.0]
    return [
        (; wealth, income, env) -> (1 + env.r) * wealth + income,   # plain property read
        (; wealth, env)         -> wealth > 9 ? env.r : 0.0,        # only at the top of the grid
        (; wealth, env)         -> wealth < 1 ? env.r : 0.0,        # only at the bottom
        (; wealth, env)         -> (g = () -> env.r; g() * wealth), # captured by a nested closure
        (; wealth, env)         -> sum(values(env)) + wealth,       # whole `env` to a callee
        (; wealth, env)         -> wealth * env[:r],                # indexed, not a property
        (; wealth, env)         -> wealth * env.prices[1],          # would throw if it were run
        (; wealth, env)         -> (e = env; e.r * wealth),         # bound to a local first
        (; wealth, env)         -> wealth * prices[1] * env.r,      # alongside a captured array
    ]
end

@testset "env-usage check — a closure that reads `env` is never reported" begin
    for f in _reading_closures()
        @test_logs min_level = Logging.Warn check_env_read_if_declared(f)
    end
end

@testset "env-usage check — a closure that declares `env` and ignores it is reported" begin
    function _ignoring_closures()
        r = 0.05
        return [
            (; wealth, income, env) -> 2 * wealth + income,                 # deps, no env
            (; wealth, env)         -> 2 * wealth + r,                      # plus a capture
            (; env)                 -> 2.0,                                 # env its only argument
            (; wealth, env)         -> [a == b ? wealth : -Inf              # a whole fiber
                                        for a in 1:11, b in 1:11],
        ]
    end
    for f in _ignoring_closures()
        @test_logs (:warn, r"never reads it") check_env_read_if_declared(f)
    end
end

@testset "env-usage check — the scopes a closure gets written in" begin
    # Top level names the body with a GlobalRef; every other scope reaches it through the shim's
    # own fields. Both must read, or the check goes blind exactly where models write closures.
    toplevel_unused = (; wealth, env) -> 2 * wealth
    @test_logs (:warn, r"never reads it") check_env_read_if_declared(toplevel_unused)

    inner(scale) = (; wealth, env) -> scale * wealth
    @test_logs (:warn, r"never reads it") check_env_read_if_declared(inner(3.0))

    nested(r) = (s -> ((; wealth, env) -> wealth * r * s))(2.0)   # two scopes deep
    @test_logs (:warn, r"never reads it") check_env_read_if_declared(nested(0.05))

    let_unused = let scale = 3.0
        (; wealth, env) -> scale * wealth
    end
    @test_logs (:warn, r"never reads it") check_env_read_if_declared(let_unused)
end

@testset "env-usage check — a closure that declares no `env` is not reported" begin
    # Nothing to warn about: the field is already filled once at construction.
    for f in ((; wealth, income) -> 2 * wealth + income, (; wealth) -> 2 * wealth)
        @test_logs min_level = Logging.Warn Source{:scalar}(f)
        @test HouseholdStages.reads_env(Source{:scalar}(f)) == false
    end
end

@testset "env-usage warning — fires as the source is constructed" begin
    # Wrapping is the production path: an env-declaring, env-unread closure warns at its own site
    # the first time its signature is read, and not again for the same closure type.
    unused = (; wealth, income, env) -> 2 * wealth + income
    @test_logs (:warn, r"never reads it") Source{:scalar}(unused)
    @test_logs min_level = Logging.Warn Source{:matrix}(unused)
end

@testset "env-usage warning — fires at stage construction, all three source forms" begin
    function _sources()
        unused_scalar = (; wealth, income, env) -> 2 * wealth + income
        used_scalar   = (; wealth, income, env) -> (1 + env.r) * wealth + income
        unused_matrix = (; wealth, income, env) -> [a == b ? 0.0 : -Inf for a in 1:11, b in 1:11]
        # A matrix closure reading `env` on one arm of a branch: reference, not evaluation, decides.
        edge_matrix   = (; wealth, env) -> [a == b ? (wealth > 9 ? env.r : 0.0) : -Inf
                                            for a in 1:11, b in 1:11]
        unused_payoff = (; before, after, env) -> -(after - before)^2
        used_payoff   = (; before, after, env) -> -(after - before)^2 * env.r
        return (; unused_scalar, used_scalar, unused_matrix, edge_matrix, unused_payoff, used_payoff)
    end
    s = _sources()

    # A ScalarField source (DeterministicContinuous's destination).
    @test_logs (:warn, r"never reads it") match_mode = :any begin
        WealthChangeStage(WARN_LAYOUT; wealth_post = s.unused_scalar, axis = :wealth)
    end
    @test_logs min_level = Logging.Warn begin
        WealthChangeStage(WARN_LAYOUT; wealth_post = s.used_scalar, axis = :wealth)
    end

    # A MatrixField source (Argmax's reward), including one that reads `env` only at a grid edge.
    @test_logs (:warn, r"never reads it") match_mode = :any begin
        ArgmaxStage(WARN_LAYOUT; axis = :wealth, reward = s.unused_matrix)
    end
    @test_logs min_level = Logging.Warn begin
        ArgmaxStage(WARN_LAYOUT; axis = :wealth, reward = s.edge_matrix)
    end

    # A pairwise `(; before, after[, env])` reward, warned as its source is wrapped.
    @test_logs (:warn, r"never reads it") match_mode = :any begin
        ContinuousArgmaxStage(WARN_LAYOUT; reward = s.unused_payoff, axis = :wealth)
    end
    @test_logs min_level = Logging.Warn begin
        ContinuousArgmaxStage(WARN_LAYOUT; reward = s.used_payoff, axis = :wealth)
    end
end

@testset "env-usage check — nothing is evaluated, and the classification is untouched" begin
    # The check reads lowered code, so a closure is not called on its account. The counter here is
    # what would catch a regression to an evaluating probe, and it doubles as the fill instrument:
    # one evaluation per cell of the 11x3 field, once per sweep that moves `env`.
    calls  = Ref(0)
    unused = (; wealth, income, env) -> (calls[] += 1; 2 * wealth + income)
    stage  = @test_logs (:warn, r"never reads it") match_mode = :any begin
        WealthChangeStage(WARN_LAYOUT; wealth_post = unused, axis = :wealth)
    end
    @test calls[] == 0                                 # env-dependent ⇒ never called at construction

    # Only a diagnostic: the closure is still env-dependent and still refills once per sweep.
    @test HouseholdStages.reads_env(Source{:scalar}(unused)) == true
    @test HouseholdStages.reads_env(stage.cache.destination.source) == true
    backward!(stage, zeros(11, 3), (; r = 0.03))
    @test calls[] == 33                                # one refill of the 11x3 field, one call per cell
end
