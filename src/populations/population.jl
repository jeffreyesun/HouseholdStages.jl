# Populations — representations of a distribution over the state space. `GriddedPopulation` holds one
# mass per layout cell. `Λ` need not sum to 1 and is never renormalized.
#TODO An off-grid representation (a swarm of agents) has no type yet; it belongs here, under the
#     kernel's linear action, not in a bespoke agent loop.

"Supertype of distribution representations. A kernel acts on these as a linear operator."
abstract type AbstractPopulation end

"A distribution as a histogram of `masses` over a layout's cells."
struct GriddedPopulation{A<:AbstractArray} <: AbstractPopulation
    masses :: A
end

"The histogram of a `GriddedPopulation`, one mass per layout cell."
masses(p::GriddedPopulation) = p.masses
Base.sum(p::GriddedPopulation)   = sum(p.masses)

"`Λ` as a `GriddedPopulation`; a population passes through."
as_population(Λ::AbstractArray)    = GriddedPopulation(Λ)
as_population(Λ::AbstractPopulation) = Λ

"The uniform `GriddedPopulation` over `layout`'s cells, at the layout's precision."
uniform_distribution(layout::GriddedLayout) =
    GriddedPopulation(fill(eltype(layout)(inv(prod(layout_size(layout)))), layout_size(layout)))

"`⟨f, Λ⟩ = Σ f·λ`, undivided by `Σ Λ`, so `⟨1, Λ⟩` is the total mass."
expectation(f::AbstractArray, Λ::GriddedPopulation) = sum(f .* masses(Λ))
expectation(f::AbstractArray, Λ::AbstractArray)     = sum(f .* Λ)
