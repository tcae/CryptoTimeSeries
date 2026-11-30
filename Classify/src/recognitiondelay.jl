#region RecognitionDelay

# Recognition delay of open predictions versus open target-run onsets
# (docs/ambition.md, option 4 measurement step; confirmation margin method 2).
# Works on prediction tables with `opentime, blockid, label, target` per coin, such as the
# RegimeTraining eval predictions, together with the coin's minute OHLCV pivot history.

"the open trade labels that start a measured target run"
const RECOGNITIONOPENLABELS = ("longopen", "shortopen")

"""Return the empty recognition events table with one row per open target-run onset."""
function recognitionevents()::DataFrame
    return DataFrame(coin=String[], side=String[], onsettime=DateTime[], runminutes=Int[],
        censoredstart=Bool[], recognized=Bool[], delayminutes=Union{Missing,Int}[],
        onsetmove=Union{Missing,Float64}[], anchormove=Union{Missing,Float64}[],
        anchorelapsed=Union{Missing,Int}[], kvalue=Union{Missing,Float64}[])
end

"""Whole minutes between two minute-aligned timestamps."""
_recognitionminutes(from::DateTime, to::DateTime)::Int = (Dates.value(to) - Dates.value(from)) ÷ 60_000

"""
    recognitionevents!(events, coin, predictions, ohlcvtimes, pivots, sigma, maxwindow)

Append one event row per `longopen`/`shortopen` target run of `predictions` (requiring
time-sorted `opentime, blockid, label, target` columns of one coin). A run starts clean
when the directly preceding minute belongs to the same block and holds a different
target; onsets behind sample gaps or block boundaries are start-censored and carry no
delay measurement. Recognition is the first run sample whose predicted label matches the
run target; `delayminutes` counts from the onset. `anchormove` measures from the trailing
`maxwindow` pivot extreme to the recognition sample and `kvalue` normalizes it by
`sigma[anchor]*sqrt(elapsed)`; both stay missing when the trailing window is incomplete
or gapped. Unrecognized runs are right-censored at their run end.
"""
function recognitionevents!(events::DataFrame, coin::AbstractString, predictions::AbstractDataFrame,
        ohlcvtimes::AbstractVector{DateTime}, pivots::AbstractVector{<:Real},
        sigma::Vector{Float64}, maxwindow::Int)::DataFrame
    @assert 2 <= maxwindow <= 14400 "require 2 <= maxwindow <= 14400; maxwindow=$maxwindow"
    @assert length(ohlcvtimes) == length(pivots) == length(sigma) "OHLCV columns of $(coin) must align: times=$(length(ohlcvtimes)), pivots=$(length(pivots)), sigma=$(length(sigma))"
    times = predictions[!, :opentime]
    targets = predictions[!, :target]
    labels = predictions[!, :label]
    blocks = predictions[!, :blockid]
    @assert issorted(times) "predictions of $(coin) are not sorted by opentime"
    n = length(times)
    ix = 1
    while ix <= n
        target = targets[ix]
        if !(string(target) in RECOGNITIONOPENLABELS)
            ix += 1
            continue
        end
        contiguousprev = (ix > 1) && (times[ix-1] == times[ix] - Minute(1)) && (blocks[ix-1] == blocks[ix])
        censoredstart = !(contiguousprev && (targets[ix-1] != target))
        stop = ix
        while (stop < n) && (targets[stop+1] == target) &&
                (times[stop+1] == times[stop] + Minute(1)) && (blocks[stop+1] == blocks[stop])
            stop += 1
        end
        recognitionoffset = findfirst(offset -> labels[ix+offset] == target, 0:(stop-ix))
        recognized = !censoredstart && !isnothing(recognitionoffset)
        side = string(target) == "longopen" ? "long" : "short"
        delay = onsetmove = anchormove = anchorelapsed = kvalue = missing
        if recognized
            delay = recognitionoffset - 1
            oix = searchsortedfirst(ohlcvtimes, times[ix])
            @assert (oix <= lastindex(ohlcvtimes)) && (ohlcvtimes[oix] == times[ix]) "OHLCV of $(coin) misses prediction opentime $(times[ix])"
            rectime = times[ix+delay]
            rix = searchsortedfirst(ohlcvtimes, rectime)
            @assert (rix <= lastindex(ohlcvtimes)) && (ohlcvtimes[rix] == rectime) "OHLCV of $(coin) misses recognition opentime $(rectime)"
            direction = side == "long" ? 1.0 : -1.0
            onsetmove = direction * (pivots[rix] - pivots[oix]) / pivots[oix]
            lo = oix - maxwindow + 1
            if (lo >= 1) && (_recognitionminutes(ohlcvtimes[lo], ohlcvtimes[oix]) == maxwindow - 1)
                window = view(pivots, lo:oix)
                extreme = side == "long" ? minimum(window) : maximum(window)
                anchorix = lo + findlast(==(extreme), window) - 1
                anchormove = direction * (pivots[rix] - extreme) / extreme
                anchorelapsed = _recognitionminutes(ohlcvtimes[anchorix], rectime)
                sig = sigma[anchorix]
                if isfinite(sig) && (sig > 0.0) && (anchorelapsed > 0)
                    kvalue = anchormove / (sig * sqrt(anchorelapsed))
                end
            end
        end
        push!(events, (String(coin), side, times[ix], stop - ix + 1, censoredstart,
            recognized, delay, onsetmove, anchormove, anchorelapsed, kvalue))
        ix = stop + 1
    end
    return events
end

"""Return the `(p50, p75, p90)` quantiles of `values` or missing entries when empty."""
function _recognitionquantiles(values::AbstractVector{<:Real})::NTuple{3,Union{Missing,Float64}}
    isempty(values) && return (missing, missing, missing)
    return Tuple(quantile(values, [0.5, 0.75, 0.9]))
end

"""
    recognitionsummary(events)

Return the per-side summary ("long"/"short"/"both") over the clean (uncensored) rows of
`events`: onset counts, recognized share and the delay, anchor-move and normalized-k
distributions of the recognized onsets.
"""
function recognitionsummary(events::DataFrame)::DataFrame
    summary = DataFrame(side=String[], onsets=Int[], censoredstarts=Int[], recognized=Int[],
        recognizedshare=Float64[], delayp50=Union{Missing,Float64}[], delayp75=Union{Missing,Float64}[],
        delayp90=Union{Missing,Float64}[], delaymean=Union{Missing,Float64}[],
        anchormovep50=Union{Missing,Float64}[], anchormovep75=Union{Missing,Float64}[],
        kp50=Union{Missing,Float64}[], kp75=Union{Missing,Float64}[], kp90=Union{Missing,Float64}[])
    for side in ("long", "short", "both")
        rows = side == "both" ? events : filter(row -> row.side == side, events)
        clean = filter(row -> !row.censoredstart, rows)
        recognizedrows = filter(row -> row.recognized, clean)
        delays = collect(skipmissing(recognizedrows.delayminutes))
        moves = collect(skipmissing(recognizedrows.anchormove))
        ks = collect(skipmissing(recognizedrows.kvalue))
        delayq = _recognitionquantiles(delays)
        moveq = _recognitionquantiles(moves)
        kq = _recognitionquantiles(ks)
        push!(summary, (side, nrow(clean), nrow(rows) - nrow(clean), nrow(recognizedrows),
            nrow(clean) > 0 ? nrow(recognizedrows) / nrow(clean) : 0.0,
            delayq[1], delayq[2], delayq[3], isempty(delays) ? missing : mean(delays),
            moveq[1], moveq[2], kq[1], kq[2], kq[3]))
    end
    return summary
end

#endregion RecognitionDelay
