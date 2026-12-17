# PointwiseScale — the two-sided diagonal scale (discount, reproduction, renorm) #
#================================================================================#
# `backward! = a·src` (scale V), `forward! = f·src` (scale Λ), each a `ScalarField` the stage refills.

struct PointwiseScale{A, F}
    a :: A    # backward scale (V_start = a · V_end)
    f :: F    # forward scale  (Λ_end  = f · Λ_start)
end

_scale(s::PointwiseScale)         = s.a.data
_forward_scale(s::PointwiseScale) = s.f.data

forward!(dest, s::PointwiseScale, src; scratch)  = (f = _forward_scale(s); @. dest = f * src; dest)
backward!(dest, s::PointwiseScale, src; scratch) = (a = _scale(s);         @. dest = a * src; dest)

operative_dim(::PointwiseScale) = nothing
