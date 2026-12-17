# GPU kernel verification for the stages with hand-written CUDA kernels in
# HouseholdStagesCUDAExt: ConsumptionSavings/ContinuousArgmax (the off-grid savings
# choice — the shared divide-and-conquer walk + parabolic vertex on the device-resident reward
# face, the same inner source as the CPU column loop), WealthChange, the discrete
# brute argmax (buy/sell-home), the choice-collapse forwards,
# ⊕ products, Mixing/Retention (dense applies plus a per-cell scan+Newton broadcast, so no bespoke
# ext code), and the two continuous-θ Gaussian siblings, MeanPreservingSpread and
# GaussianLoading (on-device scan+Newton + Gaussian-row verbs).
#
# For each case we build a CPU stage, run backward!/forward! to get a Float64
# reference, relocate the stage to the GPU with `to_device(stage, CuArray)`, re-run on
# CuArrays, and assert a tight match (bit-identical where the arithmetic order is
# shared; explicit, justified tolerances where device FMA contraction can drift a
# few ulp). Each stage family covers its operative axis leading and non-leading.

using HouseholdStages
using CUDA
using Test
using Printf
using Random
using Logging

const HS = HouseholdStages

CUDA.allowscalar(false)

include("../device_walk.jl")

# Device inputs (`V_end` / `Λ_start`) for the comparisons below.
to_dev(x::AbstractArray) = CuArray(collect(x))
to_dev(x)               = x
gpu_stage(stage::AbstractStage) = to_device(stage, CuArray)

# Tight match that lets matching ±Inf entries (borrowing-constraint cells) pass.
function match_tight(a, b; atol = 1e-10, rtol = 1e-9)
    size(a) == size(b) || return (false, Inf)
    m = 0.0
    for (x, y) in zip(a, b)
        if isinf(x) || isinf(y)
            x == y || return (false, Inf)
        else
            d = abs(x - y)
            m = max(m, d)
            isapprox(x, y; atol = atol, rtol = rtol) || return (false, m)
        end
    end
    return (true, m)
end

# Run one stage CPU vs GPU, returning (bw_ok, bw_Δ, fw_ok, fw_Δ).
function cpu_gpu_compare(stage, V_end, Λ_start, env)
    V_cpu = copy(backward!(stage, V_end, env))
    Λ_cpu = copy(forward!(stage, Λ_start))

    gstage = gpu_stage(stage)
    V_gpu  = Array(backward!(gstage, to_dev(V_end), env))
    Λ_gpu  = Array(forward!(gstage, to_dev(Λ_start)))

    bw_ok, bw_d = match_tight(V_gpu, V_cpu)
    fw_ok, fw_d = match_tight(Λ_gpu, Λ_cpu)
    return (bw_ok, bw_d, fw_ok, fw_d)
end

# --- builders -------------------------------------------------------------

# WealthChange, wealth axis leading.
function build_wc_leading()
    layout = GriddedLayout(
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
        :income => Discrete([0.5, 1.0, 1.5]),
    )
    stage = WealthChangeStage(layout;
        wealth_post = (; wealth, env) -> (1 + env.r) * wealth - 0.1,
        axis = :wealth)
    V_end = [0.3 * w + 0.1 * y for w in 1:5, y in 1:3]
    Λ = rand(5, 3); Λ ./= sum(Λ)
    (stage, V_end, Λ, (r = 0.04,))
end

# WealthChange, wealth axis NOT leading (income first).
function build_wc_nonleading()
    layout = GriddedLayout(
        :income => Discrete([0.5, 1.0, 1.5]),
        :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0, 4.0]),
    )
    stage = WealthChangeStage(layout;
        wealth_post = (; wealth, env) -> (1 + env.r) * wealth - 0.1,
        axis = :wealth)
    V_end = [0.1 * y + 0.3 * w for y in 1:3, w in 1:5]
    Λ = rand(3, 5); Λ ./= sum(Λ)
    (stage, V_end, Λ, (r = 0.04,))
end

# ConsumptionSavings at n_w = 16 — the continuous-argmax device kernel at a small grid size.
function build_cs_n16(n_w = 16)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(
            [exp(t) - 1.0 for t in range(0.0, log(21.0); length = n_w)]),
        :income => Discrete([0.6, 1.0, 1.4]),
    )
    stage = ConsumptionSavingsStage(layout; β = 0.96,
        utility = (; c) -> log(c), axis = :wealth)
    V_end = [0.1 * w + 0.05 * y for w in 1:n_w, y in 1:3]
    Λ = rand(n_w, 3); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# ConsumptionSavings at n_w = 17 — the same device kernel at a second grid size.
function build_cs_n17(n_w = 17)
    layout = GriddedLayout(
        :wealth => GriddedContinuous(
            [exp(t) - 1.0 for t in range(0.0, log(21.0); length = n_w)]),
        :income => Discrete([0.6, 1.0, 1.4]),
    )
    stage = ConsumptionSavingsStage(layout; β = 0.96,
        utility = (; c) -> log(c), axis = :wealth)
    V_end = [0.1 * w + 0.05 * y for w in 1:n_w, y in 1:3]
    Λ = rand(n_w, 3); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# ConsumptionSavings, wealth axis NOT leading.
function build_cs_nonleading(n_w = 17)
    layout = GriddedLayout(
        :income => Discrete([0.6, 1.0, 1.4]),
        :wealth => GriddedContinuous(
            [exp(t) - 1.0 for t in range(0.0, log(21.0); length = n_w)]),
    )
    stage = ConsumptionSavingsStage(layout; β = 0.96,
        utility = (; c) -> log(c), axis = :wealth)
    V_end = [0.05 * y + 0.1 * w for y in 1:3, w in 1:n_w]
    Λ = rand(3, n_w); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# --- brute argmax builders (buy/sell-home) -------------------------------
# The discrete `(max, +)` argmax over an UNORDERED axis (housing). These exercise the
# GPU brute kernel in the ext (the only JMP-fresh backward gap on device). Each uses a
# TIE-HEAVY integer-valued V_end (exact ties across the housing axis) so the first-index
# tie-break is stressed: the policy index must match CPU bit-identically, not just the value.

# Housing axis at the front (WD == 1) vs non-leading (WD == 3, pre > 1 — the real JMP layout
# where housing sits behind wealth × income). The non-leading case is the one whose fibers are
# strided in memory; the leading case has them contiguous.
function _house_layout(hpos::Int)
    h = Discrete([0.0, 1.0, 2.0, 3.0])
    w = GriddedContinuous(collect(range(0.0, 4.0; length = 6)))
    y = Discrete([0.6, 1.0, 1.4])
    return hpos == 1 ?
        GriddedLayout(:h => h, :wealth => w, :income => y) :
        GriddedLayout(:wealth => w, :income => y, :h => h)
end

# Tie-heavy continuation: small-integer values ⇒ many EXACT ties across housing, so a renter's
# argmax frequently lands on a tied set — the policy must resolve to the first (lowest) index.
function _tie_heavy_Vend(layout)
    Random.seed!(20260629)
    return float.(rand(0:2, axissize.(layout.axes)...))
end

function build_buyhome(; hpos::Int)
    layout = _house_layout(hpos)
    stage  = BuyHomeStage(layout; axis = :h, renter_index = 1)
    V_end  = _tie_heavy_Vend(layout)
    Λ = rand(axissize.(layout.axes)...); Λ ./= sum(Λ)
    (stage, V_end, Λ, nothing)
end

function build_sellhome(; hpos::Int)
    layout = _house_layout(hpos)
    stage  = SellHomeStage(layout; axis = :h, renter_index = 1)
    V_end  = _tie_heavy_Vend(layout)
    Λ = rand(axissize.(layout.axes)...); Λ ./= sum(Λ)
    (stage, V_end, Λ, nothing)
end

# A DEP-CARRYING brute reward: the reward table varies along :z, so the walk reads a different
# (after, before) face per stratum. The device path reaches it through the generic stratified seam —
# the reward field rides in as a payload and `_slice` projects it onto its dep axes — so value and
# policy must match the CPU bit-for-bit, exactly as the dep-free cases do.
function build_buyhome_dep()
    h = Discrete([0.0, 1.0, 2.0, 3.0])
    w = GriddedContinuous(collect(range(0.0, 4.0; length = 6)))
    z = Discrete([0.5, 1.5, 2.5])
    layout = GriddedLayout(:wealth => w, :h => h, :z => z)
    base   = [b - a >= 0 ? 0.5 * log1p(b - a) : -Inf for a in 1:4, b in 1:4]
    stage  = ArgmaxStage(layout; reward = (; z) -> base .+ 0.1z, axis = :h)
    Random.seed!(20260731)
    V_end = float.(rand(0:2, axissize.(layout.axes)...))
    Λ = rand(axissize.(layout.axes)...); Λ ./= sum(Λ)
    (stage, V_end, Λ, nothing)
end

const BRUTE_CASES = [
    ("BuyHome  (housing leading)",     () -> build_buyhome(hpos = 1)),
    ("BuyHome  (housing non-leading)", () -> build_buyhome(hpos = 3)),
    ("SellHome (housing leading)",     () -> build_sellhome(hpos = 1)),
    ("SellHome (housing non-leading)", () -> build_sellhome(hpos = 3)),
    ("BuyHome  (dep-carrying reward)",  build_buyhome_dep),
]

# Run one brute stage CPU vs GPU. Returns (vΔ exact, policy-mismatch count, fw_ok, fw_Δ).
# Value AND policy must be bit-identical (exact); the forward scatter uses the tight match
# (float += collision order differs between the CPU loop and the per-column GPU kernel).
function brute_cpu_gpu_compare(stage, V_end, Λ_start, env)
    V_cpu   = copy(backward!(stage, V_end, env))
    pol_cpu = copy(HS.destinations(stage.kernel))       # the chosen indices, which stay on the device
    Λ_cpu   = copy(forward!(stage, Λ_start))

    gstage  = gpu_stage(stage)
    V_gpu   = Array(backward!(gstage, to_dev(V_end), env))
    pol_gpu = Array(HS.destinations(gstage.kernel))
    Λ_gpu   = Array(forward!(gstage, to_dev(Λ_start)))

    vΔ    = maximum(abs.(V_gpu .- V_cpu))          # gate guarantees a finite value everywhere
    polmis = count(pol_gpu .!= pol_cpu)
    fw_ok, fw_d = match_tight(Λ_gpu, Λ_cpu)
    return (vΔ, polmis, fw_ok, fw_d)
end

# --- choice-collapse forward builders (grown scatter axis) ----------------
# The forward scatter axis GROWS from source to destination: the stage collapses a
# size-1 choice axis whose ArgmaxStage forward grew it (source 1 → destination 2). It
# exercises the `NearestScatterOp` grown-axis path where `size(Λ_start, WD) ≠ size(Λ_end, WD)`.
# Source has one row per column ⇒ each destination cell is written once, so the forward is
# bit-identical to the CPU scatter (no collision order).

# EndogenousExit: collapse on :exiting (the survivor/exit choice).
function build_exit_collapse()
    layout = GriddedLayout(:x => Discrete([1, 2, 3, 4]), :exiting => Discrete([0]))
    stage  = EndogenousExit(layout; bequest = 2.0)
    V_end  = reshape([3.0, 2.5, 1.0, 2.0], 4, 1)
    Λ      = reshape([0.1, 0.2, 0.3, 0.4], 4, 1)
    (stage, V_end, Λ, NamedTuple())
end

const COLLAPSE_CASES = [
    ("EndogenousExit", build_exit_collapse),
]

# --- ProductStage (⊕ direct sum) builders ---------------------------------
# Relocating a `ProductStage` recurses over each bundled factor and carries the product's OWN fused
# V/Λ tensors across — the only combinator buffer that owns arrays (a ChainStage owns
# none). These exercise that recursion with GPU-able factors: MarkovStage factors (the dense
# path) and ConsumptionSavings factors (each a ChainStage → the continuous-argmax CUDA kernel). Kept
# small (shared card). The product axis position is toggled so the fused-slice writes hit pdim ≠ 1.

# `n` uniform MarkovStage factors joined along :group (axis position toggled by `group_first`).
function build_prod_markov(; n::Int, group_first::Bool)
    P = [0.7 0.3; 0.3 0.7]
    layout = group_first ?
        GriddedLayout(:group => Discrete([1]), :z => Discrete([0.5, 1.5])) :
        GriddedLayout(:z => Discrete([0.5, 1.5]), :group => Discrete([1]))
    s  = MarkovStage(layout; axis = :z, transition_matrix = P)
    ps = product(ntuple(_ -> s, n)...; axis = :group)
    osz = layout_size(end_layout(ps)); isz = layout_size(start_layout(ps))
    V_end = reshape(collect(range(-1.0, 1.0; length = prod(osz))), osz)
    Λ = rand(isz...); Λ ./= sum(Λ)
    (ps, V_end, Λ, NamedTuple())
end

# Two ConsumptionSavings factors joined along :group — the recursion reaches the CS CUDA kernels.
function build_prod_cs(; n_w::Int = 9)
    layout = GriddedLayout(
        :wealth => GriddedContinuous([exp(t) - 1.0 for t in range(0.0, log(21.0); length = n_w)]),
        :income => Discrete([0.6, 1.0, 1.4]),
        :group  => Discrete([1]))
    cs = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c) -> log(c), axis = :wealth)
    ps = product(cs, cs; axis = :group)
    isz = layout_size(start_layout(ps))
    V_end = [0.1 * w + 0.05 * y for w in 1:n_w, y in 1:3, g in 1:2]
    Λ = rand(isz...); Λ ./= sum(Λ)
    (ps, V_end, Λ, NamedTuple())
end

const PRODUCT_CASES = [
    ("⊕ MarkovStage ×3 (group last)",  () -> build_prod_markov(n = 3, group_first = false)),
    ("⊕ MarkovStage ×2 (group first)", () -> build_prod_markov(n = 2, group_first = true)),
    ("⊕ ConsumptionSavings ×2",        () -> build_prod_cs(n_w = 9)),
]

# --- MixingStage / RetentionStage builders --------------------------------
# The blend `V = b + θ*·(a−b) − cost(θ*)` is TWO DenseKernel backward applies (batched `mul!`, the
# dense device path) plus pointwise broadcasts: one solving `max_θ θ·y − cost(θ)` per cell by the
# shared scan+Newton, one forming the conjugate value — no bespoke ext code. The primitive-stage
# relocation rule carries the `MixingKernel` (both seated DenseKernels + the θstar field) across,
# along with the io scratch and `kernel_scratch` (the two dense plans plus the `mixA`/`mixB` blend
# workspaces); the spec (K_A/K_B matrices, closures) stays host-side. RetentionStage is the
# `K_A = I` special case.
# The mixing axis position is toggled (leading vs non-leading) to drive the dense sub-applies'
# permute branch. Value AND seated policy θ* are both checked.

const MIX_POL_ATOL = 1e-6     # float θ*: Newton amplifies the dense `mul!`'s ~1e-13 reassociation

# A small column-stochastic transition on a size-`n` axis (columns sum to 1; deterministic-free so
# the blend is non-degenerate).
function _col_stochastic(n, seed)
    Random.seed!(seed)
    M = rand(n, n) .+ 0.1
    return M ./ sum(M; dims = 1)
end

# MixingStage: blend K_A (θ=1) and K_B (θ=0) on `:x`, mixing axis leading or non-leading.
function build_mixing(; axis_first::Bool, n = 4)
    K_A = _col_stochastic(n, 20260629)
    K_B = _col_stochastic(n, 20260630)
    layout = axis_first ?
        GriddedLayout(:x => Discrete(collect(1:n)), :z => Discrete([0.5, 1.0, 1.5])) :
        GriddedLayout(:z => Discrete([0.5, 1.0, 1.5]), :x => Discrete(collect(1:n)))
    stage = MixingStage(layout; axis = :x, K_A = K_A, K_B = K_B, cost_scale = inv(0.8))
    V_end = axis_first ? [0.3 * x + 0.1 * z for x in 1:n, z in 1:3] :
                         [0.1 * z + 0.3 * x for z in 1:3, x in 1:n]
    Λ = axis_first ? rand(n, 3) : rand(3, n); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# RetentionStage: K_A = I (pay to stay) vs exit_kernel (K_B), axis leading or non-leading.
function build_retention(; axis_first::Bool, n = 4)
    exit_kernel = _col_stochastic(n, 20260701)
    layout = axis_first ?
        GriddedLayout(:x => Discrete(collect(1:n)), :z => Discrete([0.5, 1.0, 1.5])) :
        GriddedLayout(:z => Discrete([0.5, 1.0, 1.5]), :x => Discrete(collect(1:n)))
    stage = RetentionStage(layout; axis = :x, exit_kernel = exit_kernel, cost_scale = inv(1.2))
    V_end = axis_first ? [0.3 * x + 0.1 * z for x in 1:n, z in 1:3] :
                         [0.1 * z + 0.3 * x for z in 1:3, x in 1:n]
    Λ = axis_first ? rand(n, 3) : rand(3, n); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

const MIXING_CASES = [
    ("Mixing    (axis leading)",     () -> build_mixing(axis_first = true)),
    ("Mixing    (axis non-leading)", () -> build_mixing(axis_first = false)),
    ("Retention (axis leading)",     () -> build_retention(axis_first = true)),
    ("Retention (axis non-leading)", () -> build_retention(axis_first = false)),
]

# Run one mixing/retention stage CPU vs GPU. Returns
# (on_dev, bw_ok, bw_Δ, pol_ok, pol_Δ, fw_ok, fw_Δ): value, seated θ*, and forward all tight.
function mixing_cpu_gpu_compare(stage, V_end, Λ_start, env)
    V_cpu   = copy(backward!(stage, V_end, env))
    pol_cpu = copy(persisted(stage).θstar)
    Λ_cpu   = copy(forward!(stage, Λ_start))

    gstage  = gpu_stage(stage)
    V_gpu   = Array(backward!(gstage, to_dev(V_end), env))
    on_dev  = gstage.kernel.θstar isa CuArray && gstage.scratch.V_start isa CuArray
    pol_gpu = Array(persisted(gstage).θstar)
    Λ_gpu   = Array(forward!(gstage, to_dev(Λ_start)))

    bw_ok,  bw_d  = match_tight(V_gpu, V_cpu)
    pol_ok, pol_d = match_tight(pol_gpu, pol_cpu; atol = MIX_POL_ATOL, rtol = MIX_POL_ATOL)
    fw_ok,  fw_d  = match_tight(Λ_gpu, Λ_cpu)
    return (on_dev, bw_ok, bw_d, pol_ok, pol_d, fw_ok, fw_d)
end

# --- ContinuousArgmaxStage builders (off-grid 1-D maximiser) --------------
# Both backends run THE SAME shared source per column — `_ca_divide_conquer_walk!` for the best
# grid node over the materialised reward face, then the closed-form PARABOLIC vertex
# `_caC_refine_vertex` for the FLOAT policy position — so CPU and GPU differ only in the outer loop
# (column sweep vs one thread per front-permuted column). The payoff never runs on the device; only
# the face (filled host-side) is consumed. The result is NOT bit-identical: the node value matches
# to sub-ulp (the same adds in the same order), but the vertex is a ratio of node-value differences,
# so GPU FMA contraction can perturb the float policy's last few bits near a flat optimum. Same
# bracketing interval, same answer, only sub-position drift — not a wrong optimum. Tolerances below
# are set to the observed magnitudes, explicitly NOT 0.

const CA_VAL_ATOL = 1e-12     # node value: observed sub-ulp; 1e-12 a tight, justified ceiling
const CA_POL_ATOL = 1e-6      # float policy position: parabolic-vertex FMA-reassociation drift (few ulp)
const CA_FWD_ATOL = 1e-7      # Young-split forward through the drifted position: observed ≤1.3e-9

# 1-D, no env, operative axis leading.
function build_ca_1d_leading()
    N      = 21
    grid   = collect(range(0.0, 10.0; length = N))
    layout = GriddedLayout(:a => GriddedContinuous(grid))
    reward = (; before, after) -> -0.5 * (after - (0.5 * before + 1.0))^2
    stage  = ContinuousArgmaxStage(layout; reward = reward, axis = :a)
    V_end  = [-0.05 * (g - 5.0)^2 for g in grid]
    Random.seed!(20260629); Λ = rand(N); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# 2-D, reward dep axis :z threaded as a kwarg, operative axis leading.
function build_ca_dep_leading()
    Na     = 16
    grid   = collect(range(0.0, 8.0; length = Na))
    zlev   = [1.0, 2.0]
    layout = GriddedLayout(:a => GriddedContinuous(grid), :z => Discrete(zlev))
    reward = (; before, after, z) -> -0.5 * (after - (0.4 * before + z))^2
    stage  = ContinuousArgmaxStage(layout; reward = reward, axis = :a)
    V_end  = [-0.05 * (g - 4.0)^2 + 0.1 * zz for g in grid, zz in zlev]
    Random.seed!(20260630); Λ = rand(Na, 2); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# env-dependent reward (the payoff takes an `env` kwarg), operative axis leading.
function build_ca_env_leading()
    N      = 41
    grid   = collect(range(0.0, 10.0; length = N))
    layout = GriddedLayout(:a => GriddedContinuous(grid))
    reward = (; before, after, env) -> -0.5 * 2.0 * (after - env.t)^2
    stage  = ContinuousArgmaxStage(layout; reward = reward, axis = :a)
    V_end  = 0.5 .* grid
    Random.seed!(20260631); Λ = rand(N); Λ ./= sum(Λ)
    (stage, V_end, Λ, (t = 5.0,))
end

# 2-D dep axis :z, operative axis NON-leading (z first → exercises permute-to-front / dep-column map).
function build_ca_dep_nonleading()
    Na     = 16
    grid   = collect(range(0.0, 8.0; length = Na))
    zlev   = [1.0, 2.0, 3.0]
    layout = GriddedLayout(:z => Discrete(zlev), :a => GriddedContinuous(grid))
    reward = (; before, after, z) -> -0.5 * (after - (0.4 * before + z))^2
    stage  = ContinuousArgmaxStage(layout; reward = reward, axis = :a)
    V_end  = [-0.05 * (g - 4.0)^2 + 0.1 * zz for zz in zlev, g in grid]
    Random.seed!(20260632); Λ = rand(3, Na); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

# env-dependent, operative axis NON-leading (y first).
function build_ca_env_nonleading()
    N      = 21
    grid   = collect(range(0.0, 10.0; length = N))
    layout = GriddedLayout(:y => Discrete([0.5, 1.5]), :a => GriddedContinuous(grid))
    reward = (; before, after, env) -> -0.5 * (after - (0.5 * before + env.t))^2
    stage  = ContinuousArgmaxStage(layout; reward = reward, axis = :a)
    V_end  = [-0.05 * (g - 5.0)^2 + 0.1 * yy for yy in [0.5, 1.5], g in grid]
    Random.seed!(20260633); Λ = rand(2, N); Λ ./= sum(Λ)
    (stage, V_end, Λ, (t = 1.0,))
end

# Bimodal reward: two wells at a' = 0.2 and 0.8 with the argmax crossing at x = env.b, which the
# origin grid straddles — so the device runs the switch detector and the two-mode seating, not only
# the vertex. Without such a case the device gate never reaches the branch.
bimodal_reward(; before, after, env) = before * after - env.b * after - 40 * (after - 0.2)^2 * (after - 0.8)^2

function build_ca_bimodal_leading()
    N      = 21
    grid   = collect(range(0.0, 1.0; length = N))
    layout = GriddedLayout(:a => GriddedContinuous(grid))
    stage  = ContinuousArgmaxStage(layout; reward = bimodal_reward, axis = :a)
    Random.seed!(20260805); Λ = rand(N); Λ ./= sum(Λ)
    (stage, zeros(N), Λ, (b = 0.54,))
end

function build_ca_bimodal_nonleading()
    N      = 21
    grid   = collect(range(0.0, 1.0; length = N))
    layout = GriddedLayout(:y => Discrete([0.5, 1.5]), :a => GriddedContinuous(grid))
    stage  = ContinuousArgmaxStage(layout; reward = bimodal_reward, axis = :a)
    Random.seed!(20260806); Λ = rand(2, N); Λ ./= sum(Λ)
    (stage, zeros(2, N), Λ, (b = 0.54,))
end

const CA_CASES = [
    ("ContinuousArgmax (no-env, leading)",  build_ca_1d_leading),
    ("ContinuousArgmax (dep-z, leading)",   build_ca_dep_leading),
    ("ContinuousArgmax (env, leading)",     build_ca_env_leading),
    ("ContinuousArgmax (dep-z, non-lead)",  build_ca_dep_nonleading),
    ("ContinuousArgmax (env, non-lead)",    build_ca_env_nonleading),
    ("ContinuousArgmax (bimodal, leading)", build_ca_bimodal_leading),
    ("ContinuousArgmax (bimodal, non-lead)",build_ca_bimodal_nonleading),
]

# How many cells each backend seated as a two-mode lottery, and whether they are the same cells. A
# vertex that drifts across a node moves a bracket by one index but can never widen it past one, so
# the straddled set is the branch's own signature and is compared exactly.
straddled(k) = findall(>(Int32(1)), Array(k.hi) .- Array(k.lo))

# Run one ContinuousArgmax stage CPU vs GPU, held to the tolerances above rather than bit-for-bit.
function ca_cpu_gpu_compare(stage, V_end, Λ_start, env)
    V_cpu   = copy(backward!(stage, V_end, env))
    pol_cpu = copy(persisted(stage).destinations)
    Λ_cpu   = copy(forward!(stage, Λ_start))

    gstage  = gpu_stage(stage)
    V_gpu   = Array(backward!(gstage, to_dev(V_end), env))
    pol_gpu = Array(persisted(gstage).destinations)
    Λ_gpu   = Array(forward!(gstage, to_dev(Λ_start)))

    vΔ     = maximum(abs.(V_gpu .- V_cpu))
    pΔ     = maximum(abs.(pol_gpu .- pol_cpu))
    fΔ     = maximum(abs.(Λ_gpu .- Λ_cpu))
    finite = all(isfinite, V_gpu) && (eltype(pol_gpu) === Float64)
    sw     = straddled(stage.kernel)
    return (vΔ, pΔ, fΔ, finite, sw, straddled(gstage.kernel) == sw)
end

# --- continuous-θ Gaussian builders (MeanPreservingSpread / GaussianLoading) ------
# The two streaming kernel-choice siblings share the banded Gaussian-row primitives and the
# scan+Newton solver, and the SAME device story: CPU and GPU differ not only by FMA contraction
# but by erf IMPLEMENTATION (openlibm vs libdevice, ulp-level), and the per-cell Newton solve
# AMPLIFIES that ulp drift through the FOC — so the float θ* policy gets a loose *_POL_ATOL and
# the value/forward budgets sit between the bit-exact discrete families and the CA float-vertex
# family. MeanPreservingSpread moves the WEIGHTS (mean fixed at x, sd θ); GaussianLoading moves the
# LANDING (mean w·(anchor + θμ), sd |w|θσ) — each gets its own cases at both axis positions.

const MPS_VAL_ATOL = 1e-9     # envelope value: erf ulp drift, flat objective at θ* ⇒ second-order in pΔ
const MPS_POL_ATOL = 1e-6     # float θ* policy: Newton amplifies the libdevice-vs-openlibm erf divergence
const MPS_FWD_ATOL = 1e-7     # forward replay through the seated Gaussian row at (possibly drifted) θ*

# MeanPreservingSpread (continuous dispersion θ, Gaussian-Young row): convex-flanked V ⇒ interior θ
# solved by the on-device scan+Newton; the env-reading closure cost exercises the device cost-closure
# seam (isbits gate). `xfirst` toggles the choice-axis position and `cell_scale` swaps the scalar
# cost for a per-cell `cost_scale` dep closure, so the fiber op reads a fresh slice per stratum.
function build_mps(; xfirst::Bool, cell_scale::Bool = false)
    xs = collect(0.0:0.5:10.0); nx = length(xs)
    layout = xfirst ?
        GriddedLayout(:x => GriddedContinuous(xs), :z => Discrete([0.5, 1.5])) :
        GriddedLayout(:z => Discrete([0.5, 1.5]), :x => GriddedContinuous(xs))
    stage  = cell_scale ?
        MeanPreservingSpreadStage(layout; axis = :x, θ_max = 2.0,
                                  cost_scale = (; x, env) -> env.λ * (1 + 0.05x),
                                  cost = (θ; env) -> θ^2) :
        MeanPreservingSpreadStage(layout; axis = :x, θ_max = 2.0,
                                  cost = (θ; env) -> env.λ * θ^2)
    Vb     = @. 2.0 * exp(-(xs - 5.0)^2 / 4.0)
    V_end  = xfirst ? [Vb[i] + 0.1 * z for i in 1:nx, z in [0.5, 1.5]] :
                      [0.1 * z + Vb[i] for z in [0.5, 1.5], i in 1:nx]
    Random.seed!(20260630)
    Λ = xfirst ? rand(nx, 2) : rand(2, nx); Λ ./= sum(Λ)
    (stage, V_end, Λ, (; λ = 0.05))
end

const GL_VAL_ATOL = 1e-12     # envelope value at the frozen θ*: flat objective ⇒ second-order in pΔ
const GL_POL_ATOL = 1e-6      # float θ* policy: Newton amplifies the libdevice-vs-openlibm erf divergence
const GL_FWD_ATOL = 1e-7      # forward replay through the seated Gaussian row at (possibly drifted) θ*

# GaussianLoading (continuous loading θ, here the risky share on a truncated-Gaussian gross
# return): concave √-wealth V ⇒ interior θ solved by the on-device scan+Newton; the nonzero cost captures a SCALAR so the
# closure stays isbits (the device cost-closure gate). Positive grid keeps s = |w|θσ > 0 off the
# deterministic branch at interior θ. `wfirst` toggles the choice-axis position.
function build_gl_gauss(; wfirst::Bool)
    ws = collect(0.5:0.25:8.0); nw = length(ws)
    κc = 0.01                                     # captured scalar ⇒ isbits closure
    layout = wfirst ?
        GriddedLayout(:wealth => GriddedContinuous(ws), :z => Discrete([0.5, 1.5])) :
        GriddedLayout(:z => Discrete([0.5, 1.5]), :wealth => GriddedContinuous(ws))
    stage  = GaussianLoadingStage(layout; axis = :wealth, anchor = 1.02,
                               increment_mean = 0.03, increment_sd = 0.2,
                               cost = (θ; env) -> κc * θ^2)
    V_end  = wfirst ? [sqrt(w) + 0.1 * z for w in ws, z in [0.5, 1.5]] :
                      [0.1 * z + sqrt(w) for z in [0.5, 1.5], w in ws]
    Random.seed!(20260729)
    Λ = wfirst ? rand(nw, 2) : rand(2, nw); Λ ./= sum(Λ)
    (stage, V_end, Λ, NamedTuple())
end

const MPS_CASES = [
    ("MeanPreservingSpread (x leading)",     () -> build_mps(xfirst = true)),
    ("MeanPreservingSpread (x non-leading)", () -> build_mps(xfirst = false)),
    ("MeanPreservingSpread (cell scale, x leading)",     () -> build_mps(xfirst = true,  cell_scale = true)),
    ("MeanPreservingSpread (cell scale, x non-leading)", () -> build_mps(xfirst = false, cell_scale = true)),
]

const GL_CASES = [
    ("GaussianLoading (wealth leading)",     () -> build_gl_gauss(wfirst = true)),
    ("GaussianLoading (wealth non-leading)", () -> build_gl_gauss(wfirst = false)),
]

# Run one continuous-θ Gaussian stage (MeanPreservingSpread OR GaussianLoading — both seat a
# `kernel.θstar` field) CPU vs GPU. `on_dev` covers the plan's two griddings as well as θ*: a
# host-resident grid still gives the right answers (the extension re-uploads it per call) and would
# slip through the value comparison, so it needs its own assertion.
function mps_cpu_gpu_compare(stage, V_end, Λ_start, env)
    V_cpu   = copy(backward!(stage, V_end, env))
    pol_cpu = copy(persisted(stage).θstar)
    Λ_cpu   = copy(forward!(stage, Λ_start))

    gstage  = gpu_stage(stage)
    V_gpu   = Array(backward!(gstage, to_dev(V_end), env))
    on_dev  = gstage.kernel.θstar isa CuArray &&
              gstage.scratch.kernel_scratch.origin_grid isa CuArray &&
              gstage.scratch.kernel_scratch.dest_grid   isa CuArray
    pol_gpu = Array(persisted(gstage).θstar)
    Λ_gpu   = Array(forward!(gstage, to_dev(Λ_start)))

    vΔ  = maximum(abs.(V_gpu .- V_cpu))
    pΔ  = maximum(abs.(pol_gpu .- pol_cpu))
    fwΔ = maximum(abs.(Λ_gpu .- Λ_cpu))
    return (vΔ, pΔ, fwΔ, on_dev)
end

# --- env-resolved array payoff builders -----------------------------------
# A `FromEnv` payoff whose env value is a layout-shaped ARRAY. The stage seats it into a
# `ScalarField`, and every refill of a relocated field routes the host-built values through the
# relocation target ON the way in: the next broadcast (`V_start .= payoff .+ V_end`,
# `Λ_end .= Λ_start .+ kernel.g`, `destinations(kernel) .= …`) mixes the payoff with device tensors
# and will not compile against a host array. The three stages below are the three shapes that reach
# a `ScalarField` — an additive value payoff, an additive measure source, and a per-cell
# destination — each run in both relocation orders (see `fromenv_cpu_gpu_compare`).

const FROMENV_LAYOUT = GriddedLayout(:x => GriddedContinuous([0.0, 1.0, 2.0]),
                                     :z => Discrete([0.5, 1.5]))

# A deterministic layout-shaped mass, normalised — no RNG, so the comparison is reproducible.
_fromenv_mass(m, n) = (Λ = [0.1 * i + 0.05 * j for i in 1:m, j in 1:n]; Λ ./ sum(Λ))

# UtilityStage with `utility = FromEnv(:u)`: the value payoff is an env array.
function build_utility_fromenv()
    stage = UtilityStage(FROMENV_LAYOUT; utility = FromEnv(:u))
    u     = [0.5 * i + 0.25 * j for i in 1:3, j in 1:2]
    V_end = [0.1 * i + 0.2 * j for i in 1:3, j in 1:2]
    (stage, V_end, _fromenv_mass(3, 2), (u = u,))
end

# EntryStage with `entry = FromEnv(:g)`: the measure source is an env array.
function build_entry_fromenv()
    stage = EntryStage(FROMENV_LAYOUT; entry = FromEnv(:g))
    g     = [0.01 * (i + j) for i in 1:3, j in 1:2]
    (stage, zeros(3, 2), _fromenv_mass(3, 2), (g = g,))
end

# DeterministicContinuousStage with `destination = FromEnv(:d)`: the per-cell landing is an env array.
function build_detcont_fromenv()
    grid   = collect(range(0.0, 4.0; length = 5))
    layout = GriddedLayout(:wealth => GriddedContinuous(grid), :income => Discrete([0.6, 1.4]))
    stage  = DeterministicContinuousStage(layout; destination = FromEnv(:d), axis = :wealth)
    d      = [0.5 * w + 0.5 for w in grid, y in 1:2]
    V_end  = [0.3 * w + 0.1 * y for w in 1:5, y in 1:2]
    (stage, V_end, _fromenv_mass(5, 2), (d = d,))
end

const FROMENV_CASES = [
    ("Utility (FromEnv array)",  build_utility_fromenv),
    ("Entry   (FromEnv array)",  build_entry_fromenv),
    ("DetCont (FromEnv array)",  build_detcont_fromenv),
]

# Run one env-resolved-array stage CPU vs GPU, in the relocation order `seat_on_host` picks:
# `true` relocates the stage the host reference just solved, `false` relocates a freshly built one,
# so the device refill is the first thing ever to seat the payoff — the order
# `build → to_device → solve` gives, and the only order `to_device(lift_jacobian(stage), …)` can
# give. Returns (on_dev, bw_ok, bw_Δ, fw_ok, fw_Δ): the device `backward!` must both agree with the
# CPU reference and leave the refilled payoff buffer device-resident.
function fromenv_cpu_gpu_compare(build; seat_on_host::Bool, atol = 1e-10, rtol = 1e-9)
    stage, V_end, Λ_start, env = build()
    V_cpu = copy(backward!(stage, V_end, env))
    Λ_cpu = copy(forward!(stage, Λ_start))

    gstage = gpu_stage(seat_on_host ? stage : first(build()))
    V_gpu  = Array(backward!(gstage, to_dev(V_end), env))
    on_dev = all(f -> !(f isa ScalarField) || f.data isa CuArray, HouseholdStages.fields(gstage))
    Λ_gpu  = Array(forward!(gstage, to_dev(Λ_start)))

    bw_ok, bw_d = match_tight(V_gpu, V_cpu; atol, rtol)
    fw_ok, fw_d = match_tight(Λ_gpu, Λ_cpu; atol, rtol)
    return (on_dev, bw_ok, bw_d, fw_ok, fw_d)
end

# --- refill derived from the last fill, on the device -----------------------
# A relocated stage starts unfilled; a device array in `env` is copied and compared on the device,
# with no scalar indexing, and mutating it in place refills. `FromEnv` narrows the comparison to its
# own key; a closure source compares the whole `env`.

"""
The device refill checks: a relocated stage's first sweep fills, an unchanged device env refills
nothing, and an env array mutated in place refills, for a `FromEnv` and a closure source.
"""
function refill_device_checks()
    layout = GriddedLayout(:loc => Discrete(1:3), :z => Discrete([0.5, 1.5]))
    host   = UtilityStage(layout; utility = (; loc, env) -> env.q[loc] + env.r)
    backward!(host, zeros(3, 2), (q = [1.0, 2.0, 3.0], r = 0.1))
    moved  = gpu_stage(host)
    starts_unfilled = all(f -> f.filled_at isa HouseholdStages.Unfilled, HouseholdStages.fields(moved))

    P = CuArray([0.5 * i + 0.25 * j for i in 1:3, j in 1:2])
    q = CuArray([1.0, 2.0, 3.0])
    checks = map(((gpu_stage(UtilityStage(layout; utility = FromEnv(:P))), (; P), P, Array(P) .+ 1),
                  (moved, (; q, r = 0.1), q, [2.1, 3.1, 4.1] .* [1 1]))) do (stage, env, held, after)
        f = only(HouseholdStages.fields(stage))
        backward!(stage, CUDA.zeros(Float64, 3, 2), env)
        kept     = f.filled_at isa CuArray ? f.filled_at : f.filled_at.q
        copied   = kept isa CuArray && kept !== held && !HouseholdStages.refill!(f, env)
        held .+= 1                                      # mutated in place on the device
        refilled = HouseholdStages.refill!(f, env)
        V        = Array(backward!(stage, CUDA.zeros(Float64, 3, 2), env))
        copied && refilled && isapprox(V, after; atol = 1e-12)
    end
    return (; starts_unfilled, fromenv = checks[1], closure = checks[2])
end

# --- dep-closure fill builders ---------------------------------------------
# A dep closure's buffer is filled by broadcasting the closure over the field's grids, where that
# buffer lives; relocation moves the grids with it. The shapes below are the ones the gate
# distinguishes, which the two `WealthChangeStage` builders above do not reach: both declare
# `wealth_post` over `:wealth` alone, so both buffers are rank 1 with five elements. `UtilityStage`
# is the field — its whole cache is the one `ScalarField`.

_depfill_mass(dims...) = (Λ = [0.05 * sum(Tuple(c)) for c in CartesianIndices(dims)]; Λ ./ sum(Λ))

"A dep closure over every axis, reading one `env` vector per location — the production shape in miniature."
function build_depfill_multiaxis(; swapped::Bool = false)
    axes   = (:wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :income => Discrete([0.5, 1.5]),
              :h => Discrete([1, 2, 3]), :location => Discrete(1:5))
    layout = GriddedLayout((swapped ? reverse(axes) : axes)...)
    stage  = UtilityStage(layout;
        utility = (; wealth, income, h, location, env) ->
            env.q[location] * wealth + env.ρ[location] * income + env.A[location] + env.δ[location] * h)
    dims   = layout_size(layout)
    env    = (q = collect(1.0:5.0) ./ 7, ρ = collect(2.0:6.0) ./ 11, A = collect(0.5:0.5:2.5), δ = collect(0.1:0.1:0.5))
    (stage, zeros(dims...), _depfill_mass(dims...), env)
end

"A rank-2 compact buffer whose two dep axes differ sharply in length — the shape a plan that moved rather than rebuilt runs on 8 strata."
function build_depfill_lopsided()
    layout = GriddedLayout(:a => Discrete(collect(1:256)), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; a, z, env) -> a * env.k + z)
    (stage, zeros(256, 2), _depfill_mass(256, 2), (k = 0.25,))
end

"A rank-1 compact buffer: a single-dep layout, whose plan fills on one stratum on either backing."
function build_depfill_rank1()
    layout = GriddedLayout(:a => Discrete(collect(1:64)), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; a, env) -> a * env.k)
    (stage, zeros(64, 2), _depfill_mass(64, 2), (k = 0.25,))
end

"An integer dep axis and a lazy `Discrete(1:n)` grid, which the plan collects."
function build_depfill_integer_axis()
    layout = GriddedLayout(:i => Discrete(1:6), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; i, env) -> 2.0 * i + env.b)
    (stage, zeros(6, 2), _depfill_mass(6, 2), (b = 1.0,))
end

"A dep axis of size 1, whose compact buffer is a singleton along the one axis it varies on."
function build_depfill_singleton_axis()
    layout = GriddedLayout(:g => Discrete([1.0]), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; g, env) -> g * env.k)
    (stage, zeros(1, 2), _depfill_mass(1, 2), (k = 3.0,))
end

"A zero-dep closure on a rank-0 buffer, which the fill pads to `(1, 1)` — one stratum and one cell."
function build_depfill_zerodep()
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; env) -> 3.0 * env.k)
    (stage, zeros(3, 2), _depfill_mass(3, 2), (k = 0.5,))
end

"A `Float32` stage, so the fill's eltype is not always `Float64`."
function build_depfill_float32()
    layout = GriddedLayout(Float32, :wealth => GriddedContinuous([0.0, 1.0, 2.0, 3.0]), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; wealth, z, env) -> wealth * env.k + z)
    (stage, zeros(Float32, 4, 2), Float32.(_depfill_mass(4, 2)), (k = 1.5f0,))
end

"A source whose dep names arrive at construction rather than as declared kwargs — a
`RuntimePayload` reading the product of its axes times `env.k`."
_runtime_named_source(axes::Tuple) =
    HS.RuntimePayload{(axes..., :env), true}(nt -> prod(nt[a] for a in axes) * nt.env.k)

function build_depfill_runtime_named()
    layout = GriddedLayout(:wealth => GriddedContinuous([0.0, 1.0, 2.0]), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = _runtime_named_source((:wealth,)))
    (stage, zeros(3, 2), _depfill_mass(3, 2), (k = 2.0,))
end

"A `Symbol` dep axis, whose levels have no device form: the fill takes the host loop and the field carries no plan."
function build_depfill_symbol_axis()
    layout = GriddedLayout(:tag => Discrete([:low, :high]), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; tag, env) -> (tag === :low ? 1.0 : 2.0) * env.k)
    (stage, zeros(2, 2), _depfill_mass(2, 2), (k = 1.5,))
end

const DEPFILL_HELD = [4.0, 5.0, 6.0]

"A source capturing a host array, which relocation does not follow into a closure: the host loop again."
function build_depfill_captured()
    layout = GriddedLayout(:loc => Discrete(1:3), :z => Discrete([0.5, 1.5]))
    held   = copy(DEPFILL_HELD)
    stage  = UtilityStage(layout; utility = let h = held; (; loc, env) -> h[loc] * env.k; end)
    (stage, zeros(3, 2), _depfill_mass(3, 2), (k = 1.5,))
end

"An `env` carrying a `String`, which is not isbits though its eltype is: the fill falls back rather than raising."
function build_depfill_string_env()
    layout = GriddedLayout(:loc => Discrete(1:3), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; loc, env) -> env.q[loc] + (env.tag === "x" ? 1.0 : 0.0))
    (stage, zeros(3, 2), _depfill_mass(3, 2), (q = [1.0, 2.0, 3.0], tag = "x"))
end

"An `env` with a non-isbits-eltype array nested inside a `NamedTuple` entry, which relocation leaves host-resident."
function build_depfill_nested_env()
    layout = GriddedLayout(:loc => Discrete(1:3), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; loc, env) -> env.q[loc] + (env.meta.tags[loc] === :on ? 1.0 : 0.0))
    (stage, zeros(3, 2), _depfill_mass(3, 2), (q = [1.0, 2.0, 3.0], meta = (tags = [:on, :off, :on],)))
end

# The cases that must agree with the host reference on both backings, in both relocation orders.
const DEPFILL_CASES = [
    ("multi-axis, env vectors",     () -> build_depfill_multiaxis(),                1e-10, 1e-9),
    ("multi-axis, axes reversed",   () -> build_depfill_multiaxis(swapped = true),  1e-10, 1e-9),
    ("rank-2, lopsided dep axes",   build_depfill_lopsided,                         1e-10, 1e-9),
    ("rank-1 compact buffer",       build_depfill_rank1,                            1e-10, 1e-9),
    ("integer axis, lazy grid",     build_depfill_integer_axis,                     1e-10, 1e-9),
    ("dep axis of size 1",          build_depfill_singleton_axis,                   1e-10, 1e-9),
    ("zero-dep, rank-0 buffer",     build_depfill_zerodep,                          1e-10, 1e-9),
    # Float32 diverges by 2 ulp, which `match_tight`'s own tolerance is 153x inside; the bar for
    # every other battery is not widened for it.
    ("Float32 stage",               build_depfill_float32,                          1e-6,  1e-6),
    ("runtime-named payload",       build_depfill_runtime_named,                    1e-10, 1e-9),
]

# The cases the gate sends to the host. They must fill correctly, leave the buffer device-resident,
# and — the first two — be refused by the field itself, where the last two are refused by what `env`
# carries and would fill where they lie under any other `env`.
const DEPFILL_FALLBACK_CASES = [
    ("Symbol dep axis",             build_depfill_symbol_axis,   true),
    ("captured host array",         build_depfill_captured,      true),
    ("String on env",               build_depfill_string_env,    false),
    ("nested non-isbits env array", build_depfill_nested_env,    false),
]

# A non-const module-level array: the closure captures nothing, is isbits, and passes the gate, yet
# the read is type-unstable and the kernel compiler refuses it. The fill must name the closure.
DEPFILL_GLOBAL = [1.0, 2.0, 3.0]

function build_depfill_global()
    layout = GriddedLayout(:loc => Discrete(1:3), :z => Discrete([0.5, 1.5]))
    stage  = UtilityStage(layout; utility = (; loc, env) -> DEPFILL_GLOBAL[loc] * env.k)
    (stage, zeros(3, 2), _depfill_mass(3, 2), (k = 1.5,))
end

# One gate-refused stage on the device: the fill runs on the host, the buffer stays where it lives,
# and the author is told once which of the conditions the source misses.
function depfill_fallback_run(build)
    stage, V_end, Λ_start, env = build()
    V_cpu   = copy(backward!(stage, V_end, env))
    gstage  = gpu_stage(first(build()))
    logger  = Test.TestLogger()
    V_gpu   = Logging.with_logger(logger) do
        Array(backward!(gstage, to_dev(V_end), env))
    end
    warns   = count(r -> r.level == Logging.Warn, logger.logs)
    on_dev  = all(f -> !(f isa ScalarField) || f.data isa CuArray, values(gstage.cache))
    ok, d   = match_tight(V_gpu, V_cpu)
    payoff  = gstage.cache.payoff
    return (on_dev, ok, d, warns, !(HS._crosses(payoff.source) && HS._crosses(payoff.grids)))
end

# --- pairwise and bulk matrix fills -------------------------------------------
# `ArgmaxStage`'s pairwise reward materializes into a memoized matrix field that fills cellwise
# where it lives, broadcasting the payoff over the after/before grids at dims 1–2 and the dep grids
# at dims 3 up; relocation moves all of them onto the device. The blockwise case is Markov's
# transition matrix: one resolved array copied whole per refill. Both must match the host reference
# in either relocation order and leave the field's backing on the device.

function build_matrixfill_pairwise()
    layout = GriddedLayout(:z => Discrete(1:4), :h => Discrete(1:7), :y => Discrete([0.5, 1.5]))
    stage  = ArgmaxStage(layout; axis = :z,
        reward = (; before, after, h, y, env) -> -abs(after - before) * env.c + h * y)
    dims   = layout_size(layout)
    (stage, zeros(dims...), _depfill_mass(dims...), (c = 1.0,))
end

function build_matrixfill_bulk()
    layout = GriddedLayout(:z => Discrete([0.5, 1.5, 2.5]), :y => Discrete([1, 2]))
    P      = [0.6 0.3 0.1; 0.2 0.5 0.3; 0.2 0.2 0.6]     # M[after, before], columns sum to one
    stage  = MarkovStage(layout; axis = :z, transition_matrix = FromEnv(:P))
    (stage, zeros(3, 2), _depfill_mass(3, 2), (P = P,))
end

const MATRIXFILL_CASES = [
    ("pairwise cellwise (Argmax)", build_matrixfill_pairwise, stage -> stage.scratch.U),
    ("blockwise FromEnv (Markov)", build_matrixfill_bulk,     stage -> stage.kernel.field),
]

function matrixfill_cpu_gpu_compare(build, field; seat_on_host::Bool)
    stage, V_end, Λ_start, env = build()
    V_cpu   = copy(backward!(stage, V_end, env))
    Λ_cpu   = copy(forward!(stage, Λ_start))
    gstage  = gpu_stage(seat_on_host ? stage : first(build()))
    mf      = field(gstage)
    on_dev  = mf.data isa CuArray && all(g -> g isa CuArray, values(mf.grids))
    V_gpu   = Array(backward!(gstage, to_dev(V_end), env))
    Λ_gpu   = Array(forward!(gstage, to_dev(Λ_start)))
    bw_ok, bw_d = match_tight(V_gpu, V_cpu)
    fw_ok, fw_d = match_tight(Λ_gpu, Λ_cpu)
    return (on_dev, bw_ok, bw_d, fw_ok, fw_d)
end

# --- Menu-bearing stage builders --------------------------------------------
# A menu-bearing ConsumptionSavings stage carrying two `cell` integrands (each one broadcast of the
# integrand over the index grid and the bound operands, where the buffer lives), an end-side moment and a `by` moment;
# and two such stages joined on `:group`, whose seed is the `cat` of the factors' seeds. The seeds
# are start-side (the field as-is) and end-side (through the stage's own adjoint).
const MOMENT_NAMES = (:C, :C_pol, :A, :A_by)
const MOMENT_SEEDS   = (:C, :A)

function build_moments_cs(; n_w::Int = 12)
    layout = GriddedLayout(
        :wealth => GriddedContinuous([exp(t) - 1.0 for t in range(0.0, log(21.0); length = n_w)]),
        :income => Discrete([0.6, 1.0, 1.4]),
        :group  => Discrete([1]))
    cs = ConsumptionSavingsStage(layout; β = 0.96, utility = (; c) -> log(c), axis = :wealth)
    w  = with_moments(cs; C = at_start((; wealth, cell) -> wealth - cell.destinations),
                      C_pol = at_start((; wealth, cell) -> cell.V_end * (wealth - cell.destinations)),
                      A = at_end(:wealth), A_by = at_end(:wealth; by = :income))
    V_end = [0.1 * w + 0.05 * y for w in 1:n_w, y in 1:3, g in 1:1]
    Λ = rand(layout_size(layout)...); Λ ./= sum(Λ)
    (w, V_end, Λ, NamedTuple())
end

function build_moments_product(; n_w::Int = 12)
    (w1, V_end, Λ, env) = build_moments_cs(; n_w)
    w2 = first(build_moments_cs(; n_w))
    ps = product(w1, w2; axis = :group)
    V2 = cat(V_end, 0.5 .* V_end; dims = 3)
    Λ2 = cat(Λ, reverse(Λ; dims = 1); dims = 3); Λ2 ./= sum(Λ2)
    (ps, V2, Λ2, env)
end

const MOMENTS_CASES = [
    ("with_moments(ConsumptionSavings) cell integrands", () -> build_moments_cs(n_w = 12)),
    ("⊕ of two menu-bearing stages",               () -> build_moments_product(n_w = 12)),
]

# One menu-bearing stage, CPU vs GPU: sweep both, compare every moment and every seed, and report
# whether the relocated pairing targets and seeds live on the device.
function moments_compare(stage, V_end, Λ_start, env)
    backward!(stage, V_end, env); forward!(stage, Λ_start)
    compute_moments!(stage, Λ_start, env)
    m_cpu = moments(stage)
    s_cpu = Dict(n => copy(HS.seed_pullback(stage, n)) for n in MOMENT_SEEDS)

    gstage = gpu_stage(stage)
    backward!(gstage, to_dev(V_end), env); forward!(gstage, to_dev(Λ_start))
    compute_moments!(gstage, to_dev(Λ_start), env)
    m_gpu = moments(gstage)
    s_gpu = Dict(n => HS.seed_pullback(gstage, n) for n in MOMENT_SEEDS)

    on_dev = all(n -> s_gpu[n] isa CuArray, MOMENT_SEEDS) &&
             all(w -> all(v -> v.value isa CuArray, values(w.moments)), _leaves(gstage))
    m_ok, m_d = match_tight(collect(Iterators.flatten(map(n -> vec([m_cpu[n];]), MOMENT_NAMES))),
                            collect(Iterators.flatten(map(n -> vec([m_gpu[n];]), MOMENT_NAMES))))
    s_ok, s_d = match_tight(vcat(map(n -> vec(s_cpu[n]), MOMENT_SEEDS)...),
                            vcat(map(n -> vec(Array(s_gpu[n])), MOMENT_SEEDS)...))
    return (on_dev, m_ok, m_d, s_ok, s_d)
end

# Every leaf of a stage tree — the stages that carry menus and seat their fields.
_leaves(s::AbstractStage) =
    isempty(components(s)) ? (s,) : Tuple(Iterators.flatten(map(_leaves, components(s))))

# --- run ------------------------------------------------------------------

const CASES = [
    ("WealthChange (wealth leading)",     build_wc_leading),
    ("WealthChange (wealth non-leading)", build_wc_nonleading),
    ("ConsumptionSavings (n_w=16)",       () -> build_cs_n16(16)),
    ("ConsumptionSavings (n_w=17)",       () -> build_cs_n17(17)),
    ("ConsumptionSavings (non-leading)",  () -> build_cs_nonleading(17)),
]

const RESIDENCY_CASES = vcat(CASES, BRUTE_CASES, CA_CASES, COLLAPSE_CASES,
                             PRODUCT_CASES, MIXING_CASES, MPS_CASES, GL_CASES, FROMENV_CASES,
                             MOMENTS_CASES, [(name, build) for (name, build, _) in MATRIXFILL_CASES],
                             [(name, build) for (name, build, _, _) in DEPFILL_CASES],
                             [(name, build) for (name, build, _) in DEPFILL_FALLBACK_CASES])

# The forward steady-state solver on a device-resident stage. `_default_Λ_init` shapes its start
# like the stage's own `V_start`, so the iterate stays where the kernels are; a host-allocated start
# would hand a `Ptr{Float64}` to a device kernel on the first sweep.

_lambda_layout() = GriddedLayout(:z => Discrete([0.5, 1.5]))
_lambda_markov() = MarkovStage(_lambda_layout(); axis = :z, transition_matrix = [0.7 0.4; 0.3 0.6])

const DEVICE_LAMBDA_CASES = [
    ("Markov leaf (:z)",      () -> _lambda_markov()),
    ("Markov ∘ Identity",     () -> _lambda_markov() ∘ IdentityStage(_lambda_layout())),
    ("Markov ⊕ Markov (:g)",  () -> begin
        L = GriddedLayout(:g => Discrete([1]), :z => Discrete([0.5, 1.5]))
        f() = MarkovStage(L; axis = :z, transition_matrix = [0.7 0.4; 0.3 0.6])
        product(f(), f(); axis = :g)
    end),
]

"""
Solve the stationary `Λ` of `stage` at `env`, seating its kernels first, and return it.
"""
function lambda_steady_state(stage, env)
    backward!(stage, zero(V_start_buffer(stage)), env)
    return solve_lambda_steady_state_given_env!(stage; tol = 1e-12)
end

# --- Device-aware construction ----------------------------------------------
# Every constructor builds from spec, which builds on the host, so a `product` over relocated
# operands and a lift of a relocated stage have to be put back on the device the operand came from.
# The two cases below are a leaf and a chain, each reading one scalar `env` field the derivative
# services can differentiate: the leaf through a moment integrand, the chain through its kernel.

_p4_layout() = GriddedLayout(:x => Discrete([1.0, 2.0]), :group => Discrete([1]))

"A menu-bearing Markov leaf whose moment reads a scalar `env` field."
build_p4_leaf() = with_moments(MarkovStage(_p4_layout(); axis = :x, transition_matrix = [0.7 0.4; 0.3 0.6]);
                               K = at_end((; x, env) -> x * env.w))

"A discounted logit chain whose choice scale rides `env`, so its Λ moves with the input too."
build_p4_chain() = with_moments(LogitChoiceStage(_p4_layout(); axis = :x, cost_matrix = [0.0 0.8; 0.3 0.0],
                                                 ε = FromEnv(:ε)) ∘
                                TimeDiscountingStage(_p4_layout(); β = 0.9); K = at_end(:x))

const P4_CASES = [("leaf  (Markov, moment reads env)", build_p4_leaf, (; w = 1.0), (:w,)),
                  ("chain (logit ∘ discount)",         build_p4_chain, (; ε = 0.5), (:ε,))]

# --- The envelope driver and the transition solver --------------------------
# Both run on the chain's own device: the envelope driver seeds its Dual sweeps there and reads them
# back for its own algebra, and the transition solver allocates its paths beside the chain's buffers,
# taking `Λ_0` and `V_T` from the host as the integration hands them over.

"A logit-savings chain in the envelope class, `Markov ∘ Logit ∘ discount` reading `r` and `w`, emitting `K`."
function build_envelope_chain(nw = 20)
    layout = GriddedLayout(:wealth => GriddedContinuous(0.0, 1.0, nw), :income => Discrete([0.8, 1.0, 1.2]))
    A      = axis_grid(layout, :wealth)
    cost   = (; income, env) -> -log.(max.(((1 + env.r) .* A .+ env.w .* income)' .- A, 1e-12))
    Θ      = [0.8 0.1 0.1; 0.1 0.8 0.1; 0.1 0.1 0.8]
    return with_moments(MarkovStage(layout; axis = :income, transition_matrix = Θ) ∘
                        LogitChoiceStage(layout; axis = :wealth, cost_matrix = cost, ε = 0.05) ∘
                        TimeDiscountingStage(layout; β = 0.96); K = at_end(:wealth))
end

function run_kernel_tests()
    @assert CUDA.functional() "CUDA not functional"
    println("CUDA functional on: ", CUDA.name(CUDA.device()))
    all_ok = true
    @testset "GPU kernels (CS + WealthChange)" begin
        for (name, build) in CASES
            stage, V_end, Λ_start, env = build()
            bw_ok, bw_d, fw_ok, fw_d = cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-38s backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, bw_d, bw_ok ? "OK" : "FAIL", fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= bw_ok & fw_ok
            @testset "$name" begin
                @test bw_ok
                @test fw_ok
            end
        end
    end
    @testset "GPU brute argmax (buy/sell-home, tie-heavy)" begin
        for (name, build) in BRUTE_CASES
            stage, V_end, Λ_start, env = build()
            vΔ, polmis, fw_ok, fw_d = brute_cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-34s value Δ=%.2e %s   policy mism=%d %s   forward Δ=%.2e %s\n",
                    name, vΔ, vΔ == 0 ? "OK" : "FAIL",
                    polmis, polmis == 0 ? "OK" : "FAIL", fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= (vΔ == 0) & (polmis == 0) & fw_ok
            @testset "$name" begin
                @test vΔ == 0           # value bit-identical
                @test polmis == 0       # policy index bit-identical, including ties
                @test fw_ok             # forward scatter matches (tight)
            end
        end
    end
    @testset "GPU ContinuousArgmaxStage (off-grid maximiser)" begin
        for (name, build) in CA_CASES
            stage, V_end, Λ_start, env = build()
            vΔ, pΔ, fΔ, finite, sw, swok = ca_cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-34s value Δ=%.2e %s   policy Δ=%.2e %s   forward Δ=%.2e %s   straddled=%d %s\n",
                    name, vΔ, vΔ <= CA_VAL_ATOL ? "OK" : "FAIL",
                    pΔ, pΔ <= CA_POL_ATOL ? "OK" : "FAIL", fΔ, fΔ <= CA_FWD_ATOL ? "OK" : "FAIL",
                    length(sw), swok ? "OK" : "FAIL")
            all_ok &= (vΔ <= CA_VAL_ATOL) & (pΔ <= CA_POL_ATOL) & (fΔ <= CA_FWD_ATOL) & finite & swok
            @testset "$name" begin
                @test finite                # value finite everywhere; policy a Float64 position
                @test vΔ <= CA_VAL_ATOL     # value sub-ulp (same optimum)
                @test pΔ <= CA_POL_ATOL     # float policy position: parabolic-vertex FMA drift
                @test fΔ <= CA_FWD_ATOL     # the seated split replayed forward
                @test swok                  # the same bins straddle a switch on both backends
                occursin("bimodal", name) && @test !isempty(sw)   # the branch is actually reached
            end
        end
    end
    @testset "GPU choice-collapse forward (grown scatter axis)" begin
        for (name, build) in COLLAPSE_CASES
            stage, V_end, Λ_start, env = build()
            # `cpu_gpu_compare` seats each side's policy (backward!) before forward!.
            bw_ok, bw_d, fw_ok, fw_d = cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-34s backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, bw_d, bw_ok ? "OK" : "FAIL", fw_d, fw_d == 0 ? "OK" : "FAIL")
            all_ok &= bw_ok & (fw_d == 0)
            @testset "$name" begin
                @test fw_d == 0         # forward scatter bit-identical: one write per destination
                @test bw_ok             # backward (the brute kernel) matches, tight
            end
        end
    end
    @testset "GPU ProductStage (⊕ direct sum)" begin
        for (name, build) in PRODUCT_CASES
            stage, V_end, Λ_start, env = build()
            # Relocation carries the product's fused tensors to the device too — assert they actually
            # landed on-device (a silent host round-trip would still pass the value match but defeat
            # the lift). Then compare CPU vs GPU backward/forward via the shared tight match.
            gstage = gpu_stage(stage)
            on_dev = gstage.buffer.V_fused isa CuArray && gstage.buffer.Λ_fused isa CuArray
            bw_ok, bw_d, fw_ok, fw_d = cpu_gpu_compare(stage, V_end, Λ_start, env)
            # The adjoints write device scratch of their own, leaving the seated V/Λ bitwise as they were.
            backward!(gstage, to_dev(V_end), env); forward!(gstage, to_dev(Λ_start))
            V_s, Λ_s = Array(V_start_buffer(gstage)), Array(Λ_end_buffer(gstage))
            dV, dΛ   = backward_adjoint!(gstage, to_dev(V_s .+ 1)), forward_adjoint!(gstage, to_dev(Λ_s .+ 1))
            adj_ok   = dV isa CuArray && dΛ isa CuArray &&
                       (V_s, Λ_s) == (Array(V_start_buffer(gstage)), Array(Λ_end_buffer(gstage)))
            @printf("%-34s fused-on-dev %s   backward Δ=%.2e %s   forward Δ=%.2e %s   adjoints %s\n",
                    name, on_dev ? "OK" : "FAIL", bw_d, bw_ok ? "OK" : "FAIL", fw_d, fw_ok ? "OK" : "FAIL",
                    adj_ok ? "OK" : "FAIL")
            all_ok &= on_dev & bw_ok & fw_ok & adj_ok
            @testset "$name" begin
                @test on_dev            # fused V/Λ live on the device (the lift's core step)
                @test adj_ok            # the adjoints leave the seated primal state undisturbed
                @test bw_ok             # per-factor backward matches the CPU reference (tight)
                @test fw_ok             # per-factor forward matches the CPU reference (tight)
            end
        end
    end
    @testset "GPU MixingStage / RetentionStage (dense blend + solved weight)" begin
        for (name, build) in MIXING_CASES
            stage, V_end, Λ_start, env = build()
            # The generic lift moves the MixingKernel (both seated DenseKernels + θstar)
            # and the V/Λ/mix scratch to the device — assert they actually landed (a silent host
            # round-trip would still pass the value match but defeat the lift). Value and forward
            # are tight (the dense `mul!` may reassociate ~1e-13 on device); θ* takes MIX_POL_ATOL.
            on_dev, bw_ok, bw_d, pol_ok, pol_d, fw_ok, fw_d =
                mixing_cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-30s on-dev %s   backward Δ=%.2e %s   policy Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, on_dev ? "OK" : "FAIL", bw_d, bw_ok ? "OK" : "FAIL",
                    pol_d, pol_ok ? "OK" : "FAIL", fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= on_dev & bw_ok & pol_ok & fw_ok
            @testset "$name" begin
                @test on_dev            # kernel θ* and V scratch live on the device (the lift's core step)
                @test bw_ok             # backward value matches the CPU reference (tight)
                @test pol_ok            # seated mixing policy θ* matches to MIX_POL_ATOL
                @test fw_ok             # forward (blended push through kA/kB) matches (tight)
            end
        end
    end
    @testset "GPU MeanPreservingSpread (continuous-θ Gaussian-Young)" begin
        for (name, build) in MPS_CASES
            stage, V_end, Λ_start, env = build()
            vΔ, pΔ, fwΔ, on_dev = mps_cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-38s value Δ=%.2e %s   policy Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, vΔ, vΔ <= MPS_VAL_ATOL ? "OK" : "FAIL",
                    pΔ, pΔ <= MPS_POL_ATOL ? "OK" : "FAIL", fwΔ, fwΔ <= MPS_FWD_ATOL ? "OK" : "FAIL")
            all_ok &= (vΔ <= MPS_VAL_ATOL) & (pΔ <= MPS_POL_ATOL) & (fwΔ <= MPS_FWD_ATOL) & on_dev
            @testset "$name" begin
                @test on_dev               # per-cell θ* policy AND plan grid live on the device
                @test pΔ <= MPS_POL_ATOL   # float θ*: Newton-amplified erf-implementation drift
                @test vΔ <= MPS_VAL_ATOL   # envelope value (flat in θ at θ* ⇒ second-order in pΔ)
                @test fwΔ <= MPS_FWD_ATOL  # forward replay through the seated Gaussian row
            end
        end
    end
    @testset "GPU GaussianLoading (continuous-θ)" begin
        for (name, build) in GL_CASES
            stage, V_end, Λ_start, env = build()
            vΔ, pΔ, fwΔ, on_dev = mps_cpu_gpu_compare(stage, V_end, Λ_start, env)
            @printf("%-38s value Δ=%.2e %s   policy Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, vΔ, vΔ <= GL_VAL_ATOL ? "OK" : "FAIL",
                    pΔ, pΔ <= GL_POL_ATOL ? "OK" : "FAIL", fwΔ, fwΔ <= GL_FWD_ATOL ? "OK" : "FAIL")
            all_ok &= (vΔ <= GL_VAL_ATOL) & (pΔ <= GL_POL_ATOL) & (fwΔ <= GL_FWD_ATOL) & on_dev
            @testset "$name" begin
                @test on_dev               # per-cell θ* policy AND plan grid live on the device
                @test pΔ <= GL_POL_ATOL    # float θ*: Newton-amplified erf-implementation drift
                @test vΔ <= GL_VAL_ATOL    # envelope value (flat in θ at θ* ⇒ second-order in pΔ)
                @test fwΔ <= GL_FWD_ATOL   # forward replay through the seated Gaussian row
            end
        end
    end
    @testset "GPU env-resolved array payoffs (FromEnv fields)" begin
        for (name, build) in FROMENV_CASES, seat_on_host in (true, false)
            order = seat_on_host ? "solve→relocate" : "relocate→solve"
            on_dev, bw_ok, bw_d, fw_ok, fw_d = fromenv_cpu_gpu_compare(build; seat_on_host)
            @printf("%-24s %-15s payoff-on-dev %s   backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, order, on_dev ? "OK" : "FAIL", bw_d, bw_ok ? "OK" : "FAIL",
                    fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= on_dev & bw_ok & fw_ok
            @testset "$name ($order)" begin
                @test on_dev            # the refilled payoff buffer lands on the device
                @test bw_ok             # backward matches the CPU reference (tight)
                @test fw_ok             # forward matches the CPU reference (tight)
            end
        end
    end
    @testset "GPU refill derived from the last fill (device arrays in env)" begin
        r = refill_device_checks()
        @printf("%-24s starts unfilled %s   FromEnv %s   closure %s\n", "refill on device",
                r.starts_unfilled ? "OK" : "FAIL", r.fromenv ? "OK" : "FAIL", r.closure ? "OK" : "FAIL")
        all_ok &= r.starts_unfilled & r.fromenv & r.closure
        @test r.starts_unfilled   # relocation resets the record, so the first device sweep fills
        @test r.fromenv           # a FromEnv device array: copied, compared, refilled when mutated
        @test r.closure           # a closure's whole env, holding a device array: the same
    end
    @testset "GPU dep-closure fills (the compact buffer filled where it lives)" begin
        for (name, build, atol, rtol) in DEPFILL_CASES, seat_on_host in (true, false)
            order = seat_on_host ? "solve→relocate" : "relocate→solve"
            on_dev, bw_ok, bw_d, fw_ok, fw_d = fromenv_cpu_gpu_compare(build; seat_on_host, atol, rtol)
            @printf("%-28s %-15s fill-on-dev %s   backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, order, on_dev ? "OK" : "FAIL", bw_d, bw_ok ? "OK" : "FAIL",
                    fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= on_dev & bw_ok & fw_ok
            @testset "$name ($order)" begin
                @test on_dev            # the refilled compact buffer stays on the device
                @test bw_ok             # the values the device fill wrote match the host reference
                @test fw_ok
            end
        end
    end
    @testset "GPU dep-closure fills the gate refuses (the host loop, once warned)" begin
        for (name, build, own_refusal) in DEPFILL_FALLBACK_CASES
            on_dev, ok, d, warns, refused = depfill_fallback_run(build)
            @printf("%-28s buffer-on-dev %s   Δ=%.2e %s   warnings=%d   refused by itself %s\n",
                    name, on_dev ? "OK" : "FAIL", d, ok ? "OK" : "FAIL", warns, refused ? "yes" : "no")
            all_ok &= on_dev & ok & (warns == 1) & (refused == own_refusal)
            @testset "$name" begin
                @test ok                       # the host fill gets the same answer
                @test on_dev                   # and leaves the buffer where it lives
                @test warns == 1               # the author is told once per buffer
                @test refused == own_refusal   # which of the three conditions the fill misses
            end
        end
    end
    @testset "GPU dep-closure fill the device compiler refuses (the refusal names the read)" begin
        # A closure reading a non-const module-level array captures nothing and passes the gate; the
        # read is type-unstable and the kernel compiler refuses the broadcast. Its `InvalidIRError`
        # carries the reason per offending call, each with the closure's own line and the name it read.
        stage, V_end, _, env = build_depfill_global()
        gstage = gpu_stage(stage)
        raised = try
            backward!(gstage, to_dev(V_end), env); ""
        catch err
            sprint(showerror, err)
        end
        named = occursin("InvalidIRError", raised) && occursin("DEPFILL_GLOBAL", raised)
        @printf("%-28s compiler refusal %s\n", "non-const global read", named ? "OK" : "FAIL")
        all_ok &= named
        @testset "non-const global read" begin
            @test named
        end
    end
    @testset "GPU cellwise and blockwise matrix fills (the memoized field refills where it lives)" begin
        for (name, build, field) in MATRIXFILL_CASES, seat_on_host in (true, false)
            order = seat_on_host ? "solve→relocate" : "relocate→solve"
            on_dev, bw_ok, bw_d, fw_ok, fw_d = matrixfill_cpu_gpu_compare(build, field; seat_on_host)
            @printf("%-28s %-15s field-on-dev %s   backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                    name, order, on_dev ? "OK" : "FAIL", bw_d, bw_ok ? "OK" : "FAIL",
                    fw_d, fw_ok ? "OK" : "FAIL")
            all_ok &= on_dev & bw_ok & fw_ok
            @testset "$name ($order)" begin
                @test on_dev            # the compact array and its plan grids are device-resident
                @test bw_ok             # the device refill matches the host reference (tight)
                @test fw_ok
            end
        end
    end
    @testset "GPU menu-bearing stage (cell integrands, pairing, seed pullback)" begin
        for (name, build) in MOMENTS_CASES
            stage, V_end, Λ_start, env = build()
            on_dev, m_ok, m_d, s_ok, s_d = moments_compare(stage, V_end, Λ_start, env)
            @printf("%-38s on-dev %s   moments Δ=%.2e %s   seeds Δ=%.2e %s\n",
                    name, on_dev ? "OK" : "FAIL", m_d, m_ok ? "OK" : "FAIL", s_d, s_ok ? "OK" : "FAIL")
            all_ok &= on_dev & m_ok & s_ok
            @testset "$name" begin
                @test on_dev            # pairing targets and seeds live on the device
                @test m_ok              # every moment matches the CPU reference (tight)
                @test s_ok              # start- and end-side seeds match the CPU reference (tight)
            end
        end
    end
    @testset "GPU device residency (every movable relocated array is a CuArray)" begin
        # The walker in `test/device_walk.jl` visits exactly what the relocation visits, so a type
        # with no rebuild rule shows up here as a host-resident array inside a relocated stage. The
        # invariant is over the arrays `MoveTo` can move: it never retypes, so an array of non-isbits
        # eltype — a `Symbol` dep grid, which has no device form — stays where it lies by design.
        for (name, build) in RESIDENCY_CASES
            stage   = first(build())
            arrays  = reachable_arrays(gpu_stage(stage))
            on_host = count(a -> !(a isa CuArray) && isbitstype(eltype(a)), arrays)
            @printf("%-38s arrays=%3d   host-resident=%d %s\n",
                    name, length(arrays), on_host, on_host == 0 ? "OK" : "FAIL")
            all_ok &= (on_host == 0) & !isempty(arrays)
            @testset "$name" begin
                @test !isempty(arrays)  # the walk reaches the stage's buffers at all
                @test on_host == 0      # every one of them is device-resident
            end
        end
    end
    @testset "GPU steady-state Λ (the solver's own start is device-resident)" begin
        for (name, build) in DEVICE_LAMBDA_CASES
            gstage  = gpu_stage(build())
            Λ_init  = HS._default_Λ_init(gstage)
            res     = lambda_steady_state(gstage, NamedTuple())
            ref     = lambda_steady_state(build(), NamedTuple())
            on_dev  = Λ_init isa CuArray && res.Λ isa CuArray
            val_ok, d = match_tight(Array(res.Λ), ref.Λ)
            @printf("%-38s Λ-init-on-dev %s   converged %s   Δ=%.2e %s\n",
                    name, on_dev ? "OK" : "FAIL", res.converged ? "OK" : "FAIL",
                    d, val_ok ? "OK" : "FAIL")
            all_ok &= on_dev & res.converged & val_ok
            @testset "$name" begin
                @test Λ_init isa CuArray    # the uniform start is allocated like the stage's V_start
                @test sum(Λ_init) ≈ 1.0
                @test res.Λ isa CuArray     # and the whole iteration stays on the device
                @test res.converged
                @test val_ok                # the device stationary Λ matches the host reference
            end
        end
    end
    @testset "GPU device-aware construction (⊕, ∘ and the lifts)" begin
        L      = _p4_layout()
        mk()   = MarkovStage(L; axis = :x, transition_matrix = [0.7 0.4; 0.3 0.6])
        resident = s -> HS._stage_device(s) === CuArray

        # A product over relocated operands is device-resident, fused buffers included, and sweeps.
        p      = gpu_stage(mk()) ⊕ gpu_stage(mk())
        href   = mk() ⊕ mk()
        V_end  = [0.1x + 0.3g for x in 1:2, g in 1:2]
        Λ      = fill(0.25, 2, 2)
        V_gpu  = Array(backward!(p, to_dev(V_end), NamedTuple()))
        Λ_gpu  = Array(forward!(p, to_dev(Λ)))
        V_cpu  = copy(backward!(href, V_end, NamedTuple()))
        Λ_cpu  = copy(forward!(href, Λ))
        fused  = p.buffer.V_fused isa CuArray && p.buffer.Λ_fused isa CuArray
        v_ok, v_d = match_tight(V_gpu, V_cpu)
        l_ok, l_d = match_tight(Λ_gpu, Λ_cpu)
        @printf("%-38s resident %s   fused %s   backward Δ=%.2e %s   forward Δ=%.2e %s\n",
                "to_device(a) ⊕ to_device(b)", resident(p) ? "OK" : "FAIL", fused ? "OK" : "FAIL",
                v_d, v_ok ? "OK" : "FAIL", l_d, l_ok ? "OK" : "FAIL")
        all_ok &= resident(p) & fused & v_ok & l_ok
        @testset "⊕ over relocated operands" begin
            @test resident(p) && fused         # the factors and the fused tensors are on the device
            @test v_ok && l_ok              # and both sweeps agree with the host product
        end

        # Every rebuild from spec lands back on the operand's device — the two lifts and the moment
        # attachment alike — and the two derivative services then run there without a scalar index,
        # agreeing with the host.
        for (name, build, env, inputs) in P4_CASES
            g      = gpu_stage(build())
            lifted = resident(with_eltype(g, Float64)) &&
                     resident(with_precision(g, Float32)) &&
                     resident(with_moments(gpu_stage(build()); M = at_end(:x)))
            grad_g = compute_steady_state_gradient(g, env; inputs, outputs = (:K,))[(inputs[1], :K)]
            grad_c = compute_steady_state_gradient(build(), env; inputs, outputs = (:K,))[(inputs[1], :K)]
            J_g    = compute_fake_news_ssj(g, env, 3; inputs, outputs = (:K,))
            J_c    = compute_fake_news_ssj(build(), env, 3; inputs, outputs = (:K,))
            g_ok, g_d = match_tight([grad_g], [grad_c]; atol = 1e-8, rtol = 1e-6)
            j_ok, j_d = match_tight(vec(J_g), vec(J_c); atol = 1e-8, rtol = 1e-6)
            @printf("%-38s lift-on-dev %s   ∂ss Δ=%.2e %s   fake-news Δ=%.2e %s\n",
                    name, lifted ? "OK" : "FAIL", g_d, g_ok ? "OK" : "FAIL", j_d, j_ok ? "OK" : "FAIL")
            all_ok &= lifted & g_ok & j_ok
            @testset "$name" begin
                @test lifted                # with_eltype, with_precision and with_moments all keep it
                @test g_ok                  # compute_steady_state_gradient runs on the device
                @test j_ok                  # so does compute_fake_news_ssj
            end
        end
    end
    @testset "GPU envelope driver and transition solver" begin
        env, kw = (; r = 0.03, w = 1.0), (; inputs = (:r,), outputs = (:K,))
        g, c    = gpu_stage(build_envelope_chain()), build_envelope_chain()
        J_g, J_c  = envelope_fake_news(g, env, 8; kw...).J, envelope_fake_news(c, env, 8; kw...).J
        e_ok, e_d = match_tight(vec(J_g), vec(J_c); atol = 1e-8, rtol = 1e-6)

        solve_steady_state_given_env!(c, env)
        Λ_0, V_T = copy(Λ_end_buffer(c)), copy(V_start_buffer(c))
        path     = [merge(env, (; r = 0.03 + 0.001 * 0.9^t)) for t in 1:6]
        tr_g     = solve_transition_given_env_path!(g, path; Λ_0, V_T)
        tr_c     = solve_transition_given_env_path!(c, path; Λ_0, V_T)
        flat(tr) = vcat(reduce(vcat, vec.(Array.(tr.V_path))), reduce(vcat, vec.(Array.(tr.Λ_path))),
                        [m[:K] for m in tr.moments_path])
        on_dev   = all(x -> x isa CuArray, [tr_g.V_path; tr_g.Λ_path])
        t_ok, t_d = match_tight(flat(tr_g), flat(tr_c))
        @printf("%-38s envelope J Δ=%.2e %s   transition on-dev %s Δ=%.2e %s\n",
                "logit-savings chain", e_d, e_ok ? "OK" : "FAIL", on_dev ? "OK" : "FAIL", t_d, t_ok ? "OK" : "FAIL")
        all_ok &= e_ok & on_dev & t_ok
        @test e_ok                  # envelope_fake_news runs on the device and agrees with the host
        @test on_dev && t_ok        # the transition's paths live on the device and agree with the host
    end
    return all_ok
end

if abspath(PROGRAM_FILE) == @__FILE__
    ok = run_kernel_tests()
    exit(ok ? 0 : 1)
end
