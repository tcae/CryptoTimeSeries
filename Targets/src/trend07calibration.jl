"""
Trend07-consistent bounce statistics to calibrate the confirmation margin `c`
(docs/ambition.md, option 2, determination method 1).

A bounce starts at a local pivot extreme. It is a *true* reversal when the pivot returns
`bandratio` relative to the extreme before touching the extreme again within `maxwindow`
minutes, a *false* bounce when the extreme is touched or crossed first, and a *timeout*
when neither happens within `maxwindow`. The maximum bounce before resolution is binned
absolutely and normalized by `sigma1*sqrt(elapsed)` with `sigma1` the trailing per-minute
return volatility at the extreme (`Features.rollingsigma` over `volwindow` minutes).
The cumulative histograms yield precision curves over confirmation thresholds.
"""
mutable struct BounceStatistics
    bandratio::Float64
    maxwindow::Int
    volwindow::Int
    absstep::Float64
    kstep::Float64
    "counts per (outcome true/false/timeout, bounce-size bin, side long/short)"
    abshist::Array{Int,3}
    khist::Array{Int,3}
    "extremes without defined sigma per side"
    skipped::Vector{Int}
    "unresolved bounces with truncated forward window per side"
    censored::Vector{Int}

    function BounceStatistics(bandratio::Real; maxwindow::Int, volwindow::Int,
            absthresholds::Int=51, kstep::Real=0.25, kthresholds::Int=41)
        @assert isfinite(bandratio) && 0 < bandratio < 1 "require 0 < bandratio < 1; bandratio=$bandratio"
        @assert 2 <= maxwindow <= 14400 "require 2 <= maxwindow <= 14400; maxwindow=$maxwindow"
        @assert 2 <= volwindow <= maxwindow "require 2 <= volwindow <= maxwindow; volwindow=$volwindow"
        @assert absthresholds >= 2 && kthresholds >= 2 "require at least 2 thresholds; absolute=$absthresholds, normalized=$kthresholds"
        @assert kstep > 0 "require kstep > 0; kstep=$kstep"
        absstep = bandratio / (absthresholds - 1)
        return new(bandratio, maxwindow, volwindow, absstep, kstep,
            zeros(Int, 3, absthresholds + 1, 2), zeros(Int, 3, kthresholds + 1, 2),
            zeros(Int, 2), zeros(Int, 2))
    end
end

"the bounce sides in histogram side-index order"
const BOUNCESIDES = ("long", "short")
"the bounce outcomes in histogram outcome-index order"
const BOUNCEOUTCOMES = ("true", "false", "timeout")

function Base.show(io::IO, stats::BounceStatistics)
    println(io, "BounceStatistics bandratio=$(stats.bandratio) maxwindow=$(stats.maxwindow) volwindow=$(stats.volwindow) bounces=$(sum(stats.abshist)) skipped=$(stats.skipped) censored=$(stats.censored)")
end

"""Scan one contiguous pivot sequence and accumulate every bounce off a local extreme."""
function _addsequencebounces!(stats::BounceStatistics, piv::AbstractVector{<:Real},
        sigma::Vector{Float64})::Nothing
    n = length(piv)
    absbins = size(stats.abshist, 2)
    kbins = size(stats.khist, 2)
    for m in 2:(n-1)
        islong = (piv[m] < piv[m-1]) && (piv[m] <= piv[m+1])
        isshort = (piv[m] > piv[m-1]) && (piv[m] >= piv[m+1])
        (islong || isshort) || continue
        sideix = islong ? 1 : 2
        sig = sigma[m]
        if !(isfinite(sig) && (sig > 0.0))
            stats.skipped[sideix] += 1
            continue
        end
        anchor = piv[m]
        direction = islong ? 1.0 : -1.0
        maxmove = 0.0
        kmax = 0.0
        outcomeix = 3  # timeout unless resolved below
        lastix = min(m + stats.maxwindow, n)
        for t in (m+1):lastix
            move = direction * (piv[t] - anchor) / anchor
            if move <= 0.0
                outcomeix = 2  # anchor touched or crossed before the band return
                break
            end
            maxmove = max(maxmove, move)
            kmax = max(kmax, move / (sig * sqrt(t - m)))
            if move >= stats.bandratio
                outcomeix = 1
                break
            end
        end
        if (outcomeix == 3) && (lastix < m + stats.maxwindow)
            stats.censored[sideix] += 1  # unresolved and truncated: outcome unknown
            continue
        end
        absix = clamp(floor(Int, maxmove / stats.absstep), 0, absbins - 1) + 1
        kix = clamp(floor(Int, kmax / stats.kstep), 0, kbins - 1) + 1
        stats.abshist[outcomeix, absix, sideix] += 1
        stats.khist[outcomeix, kix, sideix] += 1
    end
    return nothing
end

"""
    addbounces!(stats, times, pivots)

Accumulate all bounces of minute-stamped `pivots` into `stats`, restarting at
missing-minute gaps so no bounce or sigma window crosses a gap.
"""
function addbounces!(stats::BounceStatistics, times::AbstractVector{DateTime},
        pivots::AbstractVector{<:Real})::BounceStatistics
    @assert length(times) == length(pivots) "times=$(length(times)) and pivots=$(length(pivots)) must align"
    for sequence in Features.minutesequences(times)
        piv = view(pivots, sequence)
        sigma = Features.rollingsigma(piv, stats.volwindow)
        _addsequencebounces!(stats, piv, sigma)
    end
    return stats
end

"""Add the histograms and counters of `part` into `total`; parameters must match."""
function addstatistics!(total::BounceStatistics, part::BounceStatistics)::BounceStatistics
    @assert (total.bandratio == part.bandratio) && (total.maxwindow == part.maxwindow) &&
        (total.volwindow == part.volwindow) && (size(total.abshist) == size(part.abshist)) &&
        (total.kstep == part.kstep) && (size(total.khist) == size(part.khist)) "mismatching bounce statistics: total=$total, part=$part"
    total.abshist .+= part.abshist
    total.khist .+= part.khist
    total.skipped .+= part.skipped
    total.censored .+= part.censored
    return total
end

"""Return one row per side with the outcome, censored and skipped counts of `stats`."""
function bouncecounts(stats::BounceStatistics)::DataFrame
    result = DataFrame(side=String[], truecount=Int[], falsecount=Int[], timeoutcount=Int[],
        censoredcount=Int[], skippedcount=Int[])
    for (sideix, side) in enumerate(BOUNCESIDES)
        push!(result, (side, sum(stats.abshist[1, :, sideix]), sum(stats.abshist[2, :, sideix]),
            sum(stats.abshist[3, :, sideix]), stats.censored[sideix], stats.skipped[sideix]))
    end
    return result
end

"""Sum one outcome row of `hist` over all bins at or above `binix` for the side selection."""
function _confirmedcount(hist::Array{Int,3}, outcomeix::Int, binix::Int, sideixs)::Int
    return sum(sum(hist[outcomeix, binix:end, sideix]) for sideix in sideixs)
end

"""Append the precision rows of one histogram kind of `stats` to `result`."""
function _precisionrows!(result::DataFrame, hist::Array{Int,3}, kind::String, step::Float64,
        bandratio::Float64, fee::Float64)::Nothing
    nthresholds = size(hist, 2) - 1
    scopes = Dict("long" => (1,), "short" => (2,), "both" => (1, 2))
    for side in ("long", "short", "both")
        sideixs = scopes[side]
        for i in 1:nthresholds
            threshold = (i - 1) * step
            ctrue = _confirmedcount(hist, 1, i, sideixs)
            cfalse = _confirmedcount(hist, 2, i, sideixs) + _confirmedcount(hist, 3, i, sideixs)
            confirmed = ctrue + cfalse
            precision = confirmed > 0 ? ctrue / confirmed : 0.0
            expected = kind == "absolute" ?
                precision * (bandratio - threshold) - (1.0 - precision) * threshold - 2.0 * fee : missing
            push!(result, (side, kind, threshold, ctrue, cfalse, precision, expected))
        end
    end
    return nothing
end

"""
    precisioncurves(stats; fee)

Return the precision-curve table of `stats` with one row per side ("long"/"short"/"both"),
kind ("absolute"/"normalized") and threshold: the confirmed true/false counts at that
threshold (timeouts count as false) and the resulting precision. Absolute rows add the
expected net gain of entering at the threshold crossing:
`precision*(bandratio-c) - (1-precision)*c - 2*fee` (false bounces and timeouts both
approximated as a loss of `c`).
"""
function precisioncurves(stats::BounceStatistics; fee::Real=0.0008)::DataFrame
    @assert 0.0 <= fee < stats.bandratio "require 0 <= fee < bandratio=$(stats.bandratio); fee=$fee"
    result = DataFrame(side=String[], kind=String[], threshold=Float64[],
        confirmedtrue=Int[], confirmedfalse=Int[], precision=Float64[],
        expectednet=Union{Missing,Float64}[])
    _precisionrows!(result, stats.abshist, "absolute", stats.absstep, stats.bandratio, Float64(fee))
    _precisionrows!(result, stats.khist, "normalized", stats.kstep, stats.bandratio, Float64(fee))
    return result
end

"""Return the smallest threshold of side/kind rows of `curves` reaching `target` precision or `nothing`."""
function confirmationthreshold(curves::AbstractDataFrame, side::AbstractString,
        kind::AbstractString, target::Float64)::Union{Nothing,Float64}
    rows = sort(filter(row -> (row.side == side) && (row.kind == kind), curves), :threshold)
    @assert nrow(rows) > 0 "no precision rows for side=$side kind=$kind"
    for row in eachrow(rows)
        row.precision >= target && return row.threshold
    end
    return nothing
end
