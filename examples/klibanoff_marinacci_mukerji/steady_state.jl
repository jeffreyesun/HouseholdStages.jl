##############################################################################
# Klibanoff, Marinacci and Mukerji (2005) — the paper's Tables 2 and 3        #
##############################################################################

# Not a steady state, though the file keeps the examples' name: the paper's problem is static. The
# driver solves the investor block by one `backward!` from the terminal utility at each ambiguity
# aversion α the paper tabulates, reads the chosen allocation off the block, and sets it beside the
# paper's Table 2 (Example 4, δ and f) and Table 3 (Example 5, l and f), both at risk aversion a = 2.
# It then pushes a unit mass forward through the solved block: the mass is conserved, and the weight
# it lands on π₀ is the logit's tilted weight on that model, not μ.

include("model.jl")

using Printf

"`p` with the fields in `kw` replaced."
with(p::KMMParams; kw...) = KMMParams(; (k => getfield(p, k) for k in fieldnames(KMMParams))..., kw...)

"""
Solve the investor block at `p` by one `backward!` from the terminal utility: the chosen amount in
the first asset, and, from a unit mass pushed forward, the total mass and the weight on π₀.
"""
function kmm_allocation(p=kmm_params)
    hh = kmm_household(p)
    backward!(hh, terminal_utility(end_layout(hh), p), (;))
    start = zeros(layout_size(start_layout(hh)))
    compute_moments!(hh, start)                       # a policy is unweighted: no distribution
    Λ = copy(forward!(hh, start .+ 1))
    on_π0 = sum(selectdim(Λ, axis_position(end_layout(hh), :model), 1))
    return (; x=only(policies(hh).allocation), mass=sum(Λ), on_π0)
end

"""
The chosen allocation at each ambiguity aversion in `paper`, beside the paper's, for the asset pair
in `p`.
"""
function allocation_table(p, paper, title; verbosity::Int=1)
    rows = map(sort(collect(keys(paper)))) do α
        (; α, kmm_allocation(with(p; α))..., paper=paper[α])
    end
    if verbosity > 0
        println(title)
        @printf("  a = %.0f, μ = ½ on π₀(ω₁) = ¼ and π₁(ω₁) = ¾, allocation step %.0e\n", p.a, step(range(p.x_lo, p.x_hi; length=p.N_x)))
        println("       α     block      paper       |Δ|       mass    weight on π₀")
        for r in rows
            @printf("  %6.2f   %.6f   %-9s   %.1e   %.6f   %.4f\n",
                    r.α, r.x, r.paper, abs(r.x - parse(Float64, r.paper)), r.mass, r.on_π0)
        end
    end
    return rows
end

"The paper's Table 2: the amount of the dollar in the safe asset δ, the rest in f."
table_2(p=kmm_params; verbosity::Int=1) =
    allocation_table(with(p; assets=:safe),
                     Dict(0.0 => "0.1327", 0.02 => "0.132973", 2.0 => "0.158941",
                          20.0 => "0.344943", 100.0 => "0.620079", 200.0 => "0.675267"),
                     "Table 2 (Example 4): amount in the safe asset δ, the rest in the ambiguous f"; verbosity)

"The paper's Table 3: the amount of the dollar in the risky asset l, the rest in f."
table_3(p=kmm_params; verbosity::Int=1) =
    allocation_table(with(p; assets=:risky),
                     Dict(0.0 => "0.47577", 0.02 => "0.475807", 2.0 => "0.479518",
                          20.0 => "0.511136", 100.0 => "0.599734", 200.0 => "0.635793"),
                     "Table 3 (Example 5): amount in the risky asset l, the rest in the ambiguous f"; verbosity)


# Driver #
#--------#

if abspath(PROGRAM_FILE) == @__FILE__
    table_2()
    table_3()
end
