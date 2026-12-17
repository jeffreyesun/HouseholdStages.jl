"""gated tenure reward on `axis` — `-Inf` where `avail` bars the move, else `0`, as a pairwise payoff."""
_gate_reward(avail) = (; before, after) -> avail(before, after) ? 0.0 : -Inf
