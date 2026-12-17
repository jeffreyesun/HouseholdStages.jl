################################################################
# de la Croix and Doepke — balanced-growth steady state          #
################################################################

# The parent's choice does not depend on `n̄`, which only rescales the measure. The caller solves
# the choice, iterates generations with `forward!` to find the stationary distribution of human
# capital and the population growth rate `n̄` (the block's `mass_out` moment), and then solves the
# block at that `n̄`, where it conserves mass. The fertility and schooling policies are read from
# the `policy` tabulated on each choice leaf.

include("model.jl")

using Printf


"Iterate generations at the seated policy, returning the stationary distribution and its growth rate `n̄`."
function balanced_growth(hh, nbar0; env = dlcd_env(nbar0), tol = 1e-10, max_gen = 5_000)
    Λ    = fill(1.0 / prod(layout_size(start_layout(hh))), layout_size(start_layout(hh)))
    nbar = nbar0
    for _ in 1:max_gen
        Λ_next = copy(forward!(hh, Λ))
        compute_moments!(hh, Λ, env)
        mass   = moments(hh).mass_out
        nbar   = nbar0 * mass
        Λ_next ./= mass
        done   = maximum(abs.(Λ_next .- Λ)) < tol
        Λ      = Λ_next
        done && break
    end
    return Λ, nbar
end

"Solve the de la Croix–Doepke economy at its balanced growth rate."
function dlcd_steady_state(p = dlcd_params)
    hh  = dlcd_household(p)
    vfi = solve_vfi_steady_state_given_env!(hh, dlcd_env(1.0))
    Λ, nbar = balanced_growth(hh, 1.0)
    res = solve_steady_state_given_env!(hh, dlcd_env(nbar); V_init = vfi.V, Λ_init = Λ)
    n_idx  = Int.(vec(res.policies.n_index))
    n_of_h = fertility_grid(p)[n_idx]
    e_of_h = vec([res.policies.e_level[i, n_idx[i], 1] for i in eachindex(n_idx)])
    return (; res, nbar, n_of_h, e_of_h, p)
end


if abspath(PROGRAM_FILE) == @__FILE__
    println("Solving the de la Croix–Doepke economy…")
    @time sol = dlcd_steady_state()
    (; res, nbar, n_of_h, e_of_h, p) = sol
    m     = res.moments
    hgrid = skill_grid(p)
    @printf "  ΣΛ                        = %.6f\n" sum(res.Λ)
    @printf "  population growth n̄       = %.4f   births per adult = %.4f\n" nbar m.births
    @printf "  mean schooling per child  = %.4f\n" m.schooling / m.births
    @printf "  mean human capital        = %.4f\n" m.mean_h
    println("\n  Policies by parental human capital:")
    @printf "    %8s %8s %8s\n" "h" "n(h)" "e(h)"
    for i in 1:3:p.N_h
        @printf "    %8.3f %8.2f %8.3f\n" hgrid[i] n_of_h[i] e_of_h[i]
    end
    cov_nh  = m.nh - m.births * m.mean_h_parent
    schooling_rises = issorted(e_of_h) && e_of_h[end] > e_of_h[1]
    @printf "\n  cov(n, h) across parents     = %.4f\n" cov_nh
    @printf "  Poorer parents have more children: %s; and school them less: %s\n" (cov_nh < 0 && n_of_h[1] > n_of_h[end]) schooling_rises
end
