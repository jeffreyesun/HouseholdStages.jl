#############################################################
# Attanasio (2000) — (S,s) car purchases with a liquid asset #
#############################################################

# A household holds a car `d` (a grid of values) and a liquid asset `b`. The car loses value
# stochastically, a share δ of its value a year in expectation; replacing it costs the price difference, a trade-in loss proportional to the old
# car's value and a fixed cost, all paid out of liquid wealth. The transaction costs open an
# inaction band: the household keeps a depreciating car until its value drifts far enough below the
# target, then buys up to the target in one lump.
#
#   Depreciate ∘ IncomeShock ∘ Receipt ∘ ChooseCar ∘ Pay ∘ SetCar ∘ Forget ∘ ConsumptionSavings
#
# The car choice lands on an auxiliary `:car_choice` axis so that `Pay` can read both the old car
# and the new one; `SetCar` commits the choice and `Forget` sums the auxiliary axis away. Prices and
# returns are exogenous (partial equilibrium). `ChooseCar` rules out a car the household cannot pay
# for, so `Pay` never takes liquid wealth below ε.

using HouseholdStages


# Parameters #
#------------#

@kwdef struct AttanasioParams
    β      :: Float64 = 0.94
    σ      :: Float64 = 2.0                          # CRRA over nondurable consumption
    θ      :: Float64 = 0.30                         # weight on car services θ·log(1 + d/d̄)
    d̄      :: Float64 = 0.3                          # car-service scale
    r      :: Float64 = 0.02                         # liquid return
    w      :: Float64 = 1.0
    F      :: Float64 = 0.08                         # fixed cost of any car transaction
    τ      :: Float64 = 0.30                         # trade-in loss, a share of the old car's value
    ε      :: Float64 = 0.05                         # least liquid wealth a purchase must leave
    y_grid :: Vector{Float64} = [0.7, 1.0, 1.3]
    P_y    :: Matrix{Float64} = [0.80 0.15 0.05;
                                 0.10 0.80 0.10;
                                 0.05 0.15 0.80]
    car_values :: Vector{Float64} = collect(0.0:0.25:3.0)   # car value, in units of mean income
    δ      :: Float64 = 0.08                         # expected yearly depreciation, a share of the car's value
    N_b    :: Int     = 80
    b_max  :: Float64 = 10.0
end

Base.Broadcast.broadcastable(p::AttanasioParams) = Ref(p)

const attanasio_params = AttanasioParams()


# Preferences and transaction costs #
#-----------------------------------#

"Flow utility: CRRA in nondurable consumption plus the car's service flow `θ·log(1 + d/d̄)`."
u_car(c, d, p) = u_crra(c, Val(p.σ)) + p.θ * log(1 + d / p.d̄)

"Liquid outlay of replacing car `d` with car `d′`: price difference, trade-in loss and fixed cost; zero on keep."
car_outlay(d′, d, p) = d′ == d ? 0.0 : (d′ - d) + p.τ * d + p.F

"""
Depreciation as a row-stochastic matrix on the car levels: car `d` drops one level with probability
`δ·d/Δ`, so it loses `δ·d` in expectation.
"""
function depreciation_matrix(p)
    n, Δ = length(p.car_values), p.car_values[2] - p.car_values[1]
    drop = [p.δ * d / Δ for d in p.car_values]
    return [to == from - 1 ? drop[from] : to == from ? 1 - drop[from] : 0.0 for from in 1:n, to in 1:n]
end


# Household block #
#-----------------#

"""
The car-and-liquid household block. `ChooseCar` carries the transaction moments: the mass adjusting
by current car, the mass by current car, and the old and new car values of the adjusters.
"""
function attanasio_household(p = attanasio_params)
    n_car   = length(p.car_values)
    base    = (:liquid => GriddedContinuous(0.0, p.b_max, p.N_b; spacing = :log),
               :car    => GriddedContinuous(p.car_values),
               :income => Discrete(p.y_grid))
    layout  = GriddedLayout(base..., :car_choice => Discrete([1]))
    full    = GriddedLayout(base..., :car_choice => Discrete(collect(1:n_car)))
    new_car(car_choice) = p.car_values[Int(car_choice)]
    adjusts(car_choice, car) = new_car(car_choice) != car
    affordable(d′, d, liquid) = d′ == d || liquid - car_outlay(d′, d, p) ≥ p.ε

    depreciate = MarkovStage(layout; axis = :car, transition_matrix = depreciation_matrix(p)')
    shock      = MarkovStage(layout; axis = :income, transition_matrix = p.P_y')
    receipt    = WealthChangeStage(layout; axis = :liquid,
        wealth_post = (; liquid, income, env) -> (1 + env.r) * liquid + env.w * income)
    choose     = with_moments(
        ArgmaxStage(layout, full; axis = :car_choice,
            reward = (; liquid, car) -> [affordable(new_car(k), car, liquid) ? 0.0 : -Inf for k in 1:n_car, _ in 1:1]);
        adjusting      = at_end((; car_choice, car) -> Float64(adjusts(car_choice, car)); by = :car),
        mass_by_car    = at_end(1.0; by = :car),
        old_car_adjust = at_end((; car_choice, car) -> adjusts(car_choice, car) ? car : 0.0),
        new_car_adjust = at_end((; car_choice, car) -> adjusts(car_choice, car) ? new_car(car_choice) : 0.0))
    pay        = WealthChangeStage(full; axis = :liquid,
        wealth_post = (; car_choice, car, liquid) -> liquid - car_outlay(new_car(car_choice), car, p))
    set_car    = WealthChangeStage(full; axis = :car, wealth_post = (; car_choice) -> new_car(car_choice))
    forget     = ForgetfulSumStage(full; axis = :car_choice)
    savings    = ConsumptionSavingsStage(layout; β = p.β, axis = :liquid,
        utility = (; c, car) -> u_car(c, car, p))

    hh = depreciate ∘ shock ∘ receipt ∘ choose ∘ pay ∘ set_car ∘ forget ∘ savings
    return moments_at_end(hh; mean_liquid = :liquid, mean_car = :car)
end

"Exogenous prices: the liquid return and the wage."
attanasio_env(p = attanasio_params) = (; p.r, p.w)
