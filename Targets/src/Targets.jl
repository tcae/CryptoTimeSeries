"""
**! predicitions will be merged with targets.jl**
The asset can receive **predictions** within a given **time period** from algorithms or individuals by:

- assigning *increase*, *flat*, *decrease*
- target price
- target +-% from current price

Prediction algorithms are identified by name. Individuals are identified by name.

"""
module Targets

using EnvConfig, Ohlcv, TestOhlcv, Features
using DataFrames, Dates, Logging, CategoricalArrays
export TradeLabel, shortstrongopen, shortopen, shorthold, shortclose, shortstrongclose, allclose, longstrongclose, longclose, longhold, longopen, longstrongopen, ignore
export TrendPhase, down, flat, up
export HoldAnchorMode, entry_anchor, last_buy_anchor
export HoldBehaviorMode, within_maxwindow, beyond_maxwindow, no_hold
using Test

"""
verbosity =
- 0: suppress all output if not an error
- 1: log warnings
- 2: load and save messages are reported
- 3: print debug info
"""
verbosity = 1

# Trend01 removed. Trend04 is the supported trend target implementation.
# Trend02 removed. Trend04 is the supported trend target implementation.

"""
returns all possible labels. "allclose" is default.
"""
@enum TradeLabel::Int8 shortstrongopen=-5 shortopen=-4 shorthold=-3 shortclose=-2 shortstrongclose=-1 allclose=0 longstrongclose=1 longclose=2 longhold=3 longopen=4 longstrongopen=5 ignore=9

uniquelabels() = [lbl for lbl in instances(TradeLabel)]
tradelabelstrings(labels::AbstractVector{TradeLabel}=uniquelabels()) = string.(labels)

@inline function _legacytradelabelalias(lowered::AbstractString)::Union{Nothing, String}
    lowered == "longbuy" && return "longopen"
    lowered == "shortbuy" && return "shortopen"
    lowered == "longstrongbuy" && return "longstrongopen"
    lowered == "shortstrongbuy" && return "shortstrongopen"
    lowered == "longsell" && return "longclose"
    lowered == "shortsell" && return "shortclose"
    lowered == "longstrongsell" && return "longstrongclose"
    lowered == "shortstrongsell" && return "shortstrongclose"
    return nothing
end

function tradelabel(str::AbstractString, labels::AbstractVector{TradeLabel}=uniquelabels())
    lowered = lowercase(String(str))
    alias = _legacytradelabelalias(lowered)
    if !isnothing(alias)
        lowered = alias
    end
    ix = findfirst(lbl -> lowercase(string(lbl)) == lowered, labels)
    return isnothing(ix) ? allclose : labels[ix]
end
tradelabelix(tl::TradeLabel, labels::AbstractVector{TradeLabel}=uniquelabels()) = findfirst(x -> x == tl, labels)
tradelabelix(str::AbstractString, labels::AbstractVector{TradeLabel}=uniquelabels()) = tradelabelix(tradelabel(str, labels), labels)
tradelabelcode(tl::TradeLabel) = Int8(tl)

@enum TrendPhase::Int8 down=-1 flat=0 up=1 choppy=2

@enum HoldAnchorMode entry_anchor=1 last_buy_anchor=2
@enum HoldBehaviorMode within_maxwindow=1 beyond_maxwindow=2 no_hold=3

#region AbstractTargets
"Defines the targets interface that shall be provided by all target implementations. Ohlcv is provided at init and maintained as internal reference."
abstract type AbstractTargets <: EnvConfig.AbstractConfiguration end

"Adds a coin with OhlcvData to the target generation. Each coin can only have 1 associated data set. In case data is added to already added ohlcv then `supplement!` shall be called to supplement the targets data"
function setbase!(targets::AbstractTargets, ohlcv::Ohlcv.OhlcvData) error("not implemented") end

"Removes the targets of a basecoin."
function removebase!(targets::AbstractTargets) error("not implemented") end

"Add newer targets to match the recent timeline of ohlcv with the newest ohlcv datapoints, i.e. datapoints newer than last(features)"
function supplement!(targets::AbstractTargets) error("not implemented") end

"Provides a description that characterizes the features"
describe(targets::AbstractTargets) = "$(typeof(targets))"

"""
Returns a vector with all supported  
- labels ::TradeLabel for classifiers
- valuelabels ::AbstractString for regressors
"""
function uniquelabels(targets::AbstractTargets)::AbstractVector error("not implemented") end

#classifier functions:
"provides a target label Bool vector of the given label"
function labelbinarytargets(targets::AbstractTargets, label::TradeLabel, firstix::Integer, lastix::Integer) error("not implemented") end
function labelbinarytargets(targets::AbstractTargets, label::TradeLabel, startdt::DateTime, enddt::DateTime) error("not implemented") end

"provides a relative gain Float32 vector of the given label"
function labelrelativegain(targets::AbstractTargets, label::TradeLabel, firstix::Integer, lastix::Integer) error("not implemented") end
function labelrelativegain(targets::AbstractTargets, label::TradeLabel, startdt::DateTime, enddt::DateTime) error("not implemented") end

"Provides a vector of class labels ::String of the target class per sample."
function labels(targets::AbstractTargets, firstix::Integer, lastix::Integer) error("not implemented") end
function labels(targets::AbstractTargets, startdt::DateTime, enddt::DateTime) error("not implemented") end

"""
Provide a vector of relative gains of the current price compared to the target price in the future. (currentprice - targetprice) / currentprice,
which provide a means to adapt a regressor
"""
function relativegain(targets::AbstractTargets, firstix::Integer, lastix::Integer) error("not implemented") end
function relativegain(targets::AbstractTargets, startdt::DateTime, enddt::DateTime) error("not implemented") end

#regressor functions:
"""
Returns a dataframe with columns for each valuelabel and rows for each sample. The values are the target values for the regression task.
The column names are equal to uniquelabels()
"""
function labelvalues(targets::AbstractTargets, firstix::Integer, lastix::Integer)::AbstractDataFrame error("not implemented") end
function labelvalues(targets::AbstractTargets, startdt::DateTime, enddt::DateTime)::AbstractDataFrame error("not implemented") end
    
function crosscheck(trd::AbstractTargets)::Vector{String} return String[] end
function crosscheck(trd::AbstractTargets, labels::AbstractVector{<:TradeLabel}, pivots::AbstractVector{<:AbstractFloat})::Vector{String} return String[] end

#region AbstractTargets

function labeldistribution(targets::CategoricalArray)
    labels = levels(targets)
    cnt = zeros(Int, length(labels))
    # println("before oversampling: $(Distributions.fit(UnivariateFinite, categorical(traintargets))))")
    for tl in targets
        cnt[levelcode(tl)] += 1
    end
    targetcount = size(targets, 1)
    dist = [(labels[i], round(cnt[i] / targetcount*100, digits=1)) for i in eachindex(labels)]
    (verbosity >= 3) && println("target label distribution in %: ", dist)
    return dist
end

labeldistribution(targets::AbstractVector{T}) where {T<:AbstractString} = labeldistribution(categorical(targets; levels=unique(targets), compress=true))

function labeldistribution(targets::AbstractVector{T}) where {T<:TradeLabel}
    cnt = Dict()
    # println("before oversampling: $(Distributions.fit(UnivariateFinite, categorical(traintargets))))")
    for tl in targets
        if tl in keys(cnt)
            cnt[tl] += 1
        else
            cnt[tl] = 1
        end
    end
    targetcount = size(targets, 1)
    dist = [(lab, round(labcnt / targetcount*100, digits=1)) for (lab, labcnt) in cnt]
    (verbosity >= 3) && println("target label distribution in %: ", dist)
    return dist
end

"""
Go back in index look for a more actual price extreme than the one from horizontal regression.
If regression of buyix is >0 then look back for a maximum else it is a falling slope then look back for a minimum.
"""
function absmaxindex(prices, regressions, buyix, sellix)
    comparison = regressions[buyix] > 0 ? (>) : (<)
    maxsellix = sellix
    while (sellix > buyix)
        sellix -= 1
        if comparison(prices[sellix], prices[maxsellix])
            maxsellix = sellix
        end
    end
    return maxsellix
end

"""
- defines the relative transaction thresholds
    - buy long at more than *longopen* gain potential from current price
    - hold long above *longhold* gain potential from current price
    - close long position below *longhold* gain potential from current price
    - buy short at or lower than *shortopen* loss potential from current price
    - hold short below *shorthold* loss potential from current price
    - close short position above *shorthold* loss potential from current price
- Targets.defaultlabelthresholds provides default thresholds
"""
struct LabelThresholds
    longopen::Float32
    longhold::Float32
    shorthold::Float32
    shortopen::Float32
end
LabelThresholds(;longopen, longhold, shorthold, shortopen) = LabelThresholds(longopen, longhold, shorthold, shortopen)
thresholds(lt::LabelThresholds)::NamedTuple = (longopen=lt.longopen, longhold=lt.longhold, shorthold=lt.shorthold, shortopen=lt.shortopen)
thresholds(lt::NamedTuple)::LabelThresholds = LabelThresholds(lt.longopen, lt.longhold, lt.shorthold, lt.shortopen)

defaultlabelthresholds = LabelThresholds(0.03, 0.005, -0.005, -0.03)

"""
Because the trade signals are not independent classes but an ordered set of actions, this function returns the labels that correspond to specific thresholds:

- The folllowing invariant is assumed: `longopen > longhold >= 0 >= shorthold > shortopen`
- a long gain shall be above `longopen` threshold for a longopen signal
- bought assets shall be held (but not bought) if the remaining gain is above `longhold` threshold
- bought assets shall be closed if the remaining gain is below `longhold` threshold
- a short gain shall be below `shortopen` for a shortopen signal
- borrowed (shortopen) assets shall be held if the remaining loss is below `shorthold`
- borrowed (shortopen) assets shall be closed if the remaining loss is above `shorthold`
- all thresholds are relative gain values: if backward relative then the relative gain is calculated with the target price otherwise with the current price

"""
function getlabels(relativedist, labelthresholds::LabelThresholds)
    lt = labelthresholds
    rd = relativedist
    lastbuy = "nobuy"

    function settradestate(newstate)
        if newstate == "longhold"
            if lastbuy != "longopen"
                lastbuy = "nobuy"
                newstate = "ignore"
            end
        elseif newstate == "longopen"
            lastbuy = "longopen"
        elseif newstate == "shortopen"
            lastbuy = "shortopen"
        elseif newstate == "shorthold"
            if lastbuy != "shortopen"
                lastbuy = "nobuy"
                newstate = "ignore"
            end
        elseif newstate == "allclose"
            if !(lastbuy in ["shortopen", "longopen"])
                newstate = "ignore"
            elseif lastbuy == "longopen"
                newstate = "longclose"
            elseif lastbuy == "shortopen"
                newstate = "shortclose"
            end
        else
            @error "unexpected newstate=$newstate"
        end
        return newstate
    end

    labels = [(rd >= lt.longopen ? settradestate("longopen") :
                (rd >= lt.longhold ? settradestate("longhold") :
                    (rd <= lt.shortopen ? settradestate("shortopen") :
                        (rd <= lt.shorthold ? settradestate("shorthold") :
                            settradestate("allclose"))))) for rd in relativedist]
    return labels
end

function relativedistances(prices::Vector{T}, pricediffs, priceix, backwardrelative=true) where {T<:Real}
    if backwardrelative
        relativedist = [(priceix[ix] == 0 ? T(0.0) : pricediffs[ix] / prices[abs(priceix[ix])]) for ix in 1:size(prices, 1)]
    else
        relativedist = pricediffs ./ prices
    end
end

function continuousdistancelabels(prices::Vector{T}, labelthresholds::LabelThresholds) where T<:AbstractFloat
    pricediffs, priceix = Features.nextpeakindices(prices, labelthresholds.longopen, labelthresholds.shortopen)
    relativedist = relativedistances(prices, pricediffs, priceix, false)
    labels = getlabels(relativedist, labelthresholds)
    return labels, relativedist, pricediffs, priceix
end


mutable struct PriceExtreme
    peakix  # vector of signed indices (positive for maxima, negative for minima)
    gain  # current cumulated gain since anchorix
    labelthresholds::LabelThresholds
    function PriceExtreme(f2, regrwindow, labelthresholds::LabelThresholds=defaultlabelthresholds)
        if isnothing(f2)
            extremesix = Int64[]
        else
            prices = Ohlcv.dataframe(f2.ohlcv).pivot
            regr = f2.regr[regrwindow].xtrmix
            regr = [sign(regr[rix]) * Features.ohlcvix(f2, abs(regr[rix])) for rix in eachindex(regr)]  # translate to price index
            # println("PriceExtreme regr=$regr")
            # fill array of price extremes by backward search from regression extremes
            extremesix = [sign(regr[rix]) * Features.extremepriceindex(prices, rix == lastindex(regr) ? abs(regr[rix]) : abs(regr[rix])-1 , rix == firstindex(regr) ? f2.firstix : abs(regr[rix-1]), (regr[rix] > 0)) for rix in eachindex(regr)]
            extremesix = Int64[]
            for rix in eachindex(regr)
                startrix = rix == lastindex(regr) ? abs(regr[rix]) : abs(regr[rix])-1
                endrix = rix == firstindex(regr) ? f2.firstix : abs(regr[rix-1])
                maxsearch = regr[rix] > 0
                peakindex = sign(regr[rix]) * Features.extremepriceindex(prices, startrix, endrix, maxsearch)
                @assert length(extremesix) > 0 ? abs(peakindex) > abs(last(extremesix)) : true
                push!(extremesix, peakindex)
            end
            if abs(last(extremesix)) < abs(last(regr))  # add end peak to have the end slope considered in gain
                push!(extremesix, -last(regr))
                push!(regr, -last(regr))
            end
            if abs(first(extremesix)) > firstindex(prices) # add start peak to have the first slope considered in gain
                pushfirst!(extremesix, -sign(first(extremesix)) * firstindex(prices))
                pushfirst!(regr, first(extremesix))
            end
        end
        return new(extremesix, 0.0, labelthresholds)
    end
end

function Base.show(io::IO, pe::PriceExtreme)
    println(io, "PriceExtreme len(peakix)=$(length(pe.peakix)) gain=$(pe.gain) labelthresholds=$(pe.labelthresholds)")
end

function gain(prices::Vector{T}, ix1::K, ix2::K, labelthresholds::LabelThresholds) where {T<:AbstractFloat, K<:Integer}
    g = Features.relativegain(prices, abs(ix1), abs(ix2))
    if g > 0
        g = g >= labelthresholds.longopen ? g : 0.0
    else
        g = g <= labelthresholds.shortopen ? abs(g) : 0.0
    end
    return g
end

function gain(prices::Vector{T}, peakix::Vector{K}, labelthresholds::LabelThresholds) where {T<:AbstractFloat, K<:Integer}
    g = 0.0
    for i in eachindex(peakix)
        if i > firstindex(peakix)
            g += gain(prices, peakix[i-1], peakix[i], labelthresholds)
        end
    end
    return g
end

mutable struct ToporderElem
    pix   # peak index
    rwarr # signed regression window array (negative = minimum, positive = maximum)
end

mutable struct GraphElem
    pix   # peak (=extreme) index
    gain  # relative gain if above threshold otherwise 0.0
    rw    # signed regression window (negative = minimum, positive = maximum)
end


" Returns peakarr with each extreme index only once for a maximum and once for a minimum in sorted order as tuple of (positive extreme index, weight=Inf, array of signed regression minutes)"
function reducepeakarr(peakarr::Vector{ToporderElem}, startix)  # peakarr = [(extreme index, signed regression minutes),()], startix = index within peakarr
    reducedpeakarr = [ToporderElem(0, [0])]
    startix = firstindex(peakarr)
    while startix <=lastindex(peakarr)
        endix = startix
        pix = peakarr[startix].pix
        while (endix < lastindex(peakarr)) && (pix == peakarr[endix].pix)
            endix += 1
        end
        # create arrays of signed regression minutes from consecutive tuples with same pix
        rwarrmax = [first(peakarr[i].rwarr) for i in startix:endix if (pix == peakarr[i].pix) && (sign(first(peakarr[i].rwarr)) == 1)]
        if length(rwarrmax) > 0
            push!(reducedpeakarr, ToporderElem(pix, rwarrmax))
        end
        rwarrmin = [first(peakarr[i].rwarr) for i in startix:endix if (pix == peakarr[i].pix) && (sign(first(peakarr[i].rwarr)) == -1)]
        if length(rwarrmin) > 0
            push!(reducedpeakarr, ToporderElem(-pix, rwarrmin))
        end
        startix += length(rwarrmax) + length(rwarrmin)
        @assert length(rwarrmax) + length(rwarrmin) > 0 "peakarr=$peakarr startix=$startix endix=$endix"
    end
    ToporderElem(last(reducedpeakarr).pix+1000000, [0])
    return reducedpeakarr
end

graphelemcomparison(a, b) = (a.pix == b.pix) && (a.rw == b.rw)

notinarray(array, element) = isnothing(findfirst(x -> graphelemcomparison(x, element), array))

function peaksuccessors(rwset::Set, peaktuplearr::Vector{ToporderElem}, startix, prices, labelthresholds::LabelThresholds)
    tuplearr = []
    pix = abs(peaktuplearr[startix].pix)
    @assert all(x -> x == sign(first(peaktuplearr[startix].rwarr)), sign.(peaktuplearr[startix].rwarr))  # all of same sign?
    pixsign = sign(first(peaktuplearr[startix].rwarr))
    rws = copy(rwset)
    ix = startix + 1
    while (ix <= lastindex(peaktuplearr)) && (!isempty(rws))
        if pix < abs(peaktuplearr[ix].pix)
            for rw in peaktuplearr[ix].rwarr
                if ((abs(rw) in rws) || (rw == 0)) && (pixsign != sign(rw))  # pixsign == 0 will be connected to maxima and minima
                    delete!(rws, abs(rw))
                    if  (ix < firstindex(peaktuplearr)) || (ix > lastindex(peaktuplearr)) ||
                        (pix < firstindex(prices)) || (pix > lastindex(prices)) ||
                        (peaktuplearr[ix].pix < firstindex(prices)) || (peaktuplearr[ix].pix > lastindex(prices))
                        g = 0.000001  # very small gain to incentive reproducable behavior - it also supports longer instead of shorter paths
                    else
                        g = gain(prices, pix, peaktuplearr[ix].pix, labelthresholds)
                    end
                    push!(tuplearr, GraphElem(peaktuplearr[ix].pix, g, rw))
                end
            end
        end
        ix += 1
    end
    return tuplearr  # of format (positive prices index of extreme, gain, signed regression minutes depending of max/min)
end

function computebestpath(graph, toporder::Vector{ToporderElem}, startpix, maxgain)
    # vertex is an extreme index (a.k.a pix)
    distances = Dict(pix => 0.0 for pix in keys(graph))
    predecessors = Dict{Integer, Union{Nothing, ToporderElem}}(pix => nothing for pix in keys(graph))
    distances[startpix] = maxgain

    for vertex in toporder
        for ge in graph[vertex.pix]
            if distances[vertex.pix] + ge.gain > distances[ge.pix]
                distances[ge.pix] = distances[vertex.pix] + ge.gain
                predecessors[ge.pix] = vertex
            end
        end
    end
    return distances, predecessors
end

function tracepath(predecessors::Dict{Integer, Union{Nothing, Targets.ToporderElem}}, startvertex::Targets.ToporderElem, lastvertex::Targets.ToporderElem)
    path = []
    current_vertex = lastvertex
    while !isnothing(current_vertex) && (current_vertex.pix != startvertex.pix)
        pushfirst!(path, current_vertex)
        current_vertex = predecessors[current_vertex.pix]
    end
    pushfirst!(path, startvertex)
    return path
end

"""
Returns a Dict{regression window => PriceExtreme} of best prices index extremes
including the special regressionwindow key "combi" that represents the best combination of extremes across the various regression windows.
- `regrwinarr` may contain a subset of available regressionwindow minutes, e.g. `[5, 15]`, to reduce the best target combination to those.
"""
function peaksbeforeregressiontargets(f2::Features.Features002; labelthresholds::LabelThresholds=defaultlabelthresholds, regrwinarr=nothing)::Dict
    debug = false
    @debug "Targets.peaksbeforeregressiontargets" begin
        debug = true
    end
    maxgain = 100000.0
    prices = Ohlcv.dataframe(f2.ohlcv).pivot
    @assert !isnothing(prices)
    # pe = Dict(rw => PriceExtreme(f2, rw, labelthresholds) for rw in keys(f2.regr))
    pe = Dict()
    for rw in keys(f2.regr)
        if isnothing(regrwinarr) || (rw in regrwinarr)
            pe[rw] = PriceExtreme(f2, rw, labelthresholds)
        end
    end

    peakarr = sort([ToporderElem(abs(pix), [sign(pix) * rw]) for rw in keys(pe) for pix in pe[rw].peakix], by = x -> x.pix, rev=false)
    # peakarr contains now a sorted list of tuple of (positive extreme indices, signed regression minutes depending of max/min)
    # multiple equal peak indices can be in peakarr from different regression windows

    reducedpeakarr = reducepeakarr(peakarr, nothing)
    # now reducedpeakarr has each extreme index only once in sorted order as tuple of (positive extreme index, weight=Inf, array of signed regression minutes)

    rwset = Set([rw for rw in keys(pe)])
    peakgraph = Dict()
    for ix in eachindex(reducedpeakarr)
        pix = reducedpeakarr[ix].pix
        psucc = peaksuccessors(rwset, reducedpeakarr, ix, prices, labelthresholds)
        peakgraph[pix] = psucc
    end
    _, predecessors = computebestpath(peakgraph, reducedpeakarr, first(reducedpeakarr).pix, maxgain)
    bestpath = tracepath(predecessors, first(reducedpeakarr), last(reducedpeakarr))
    @debug "ToporderElem {pix = peak index in prices, rwarr = regressions windows} - = minimum, + = maximum" bestpath
    peakix = [toe.pix for toe in bestpath if firstindex(prices) <= abs(toe.pix) <= lastindex(prices)]
    for (rw, p) in pe
        p.gain = gain(prices, p.peakix, labelthresholds)
    end
    pe["combi"] = PriceExtreme(nothing, "combi", labelthresholds)
    pe["combi"].peakix = peakix
    pe["combi"].gain = gain(prices, peakix, labelthresholds)
    return pe
end

function continuousdistancelabels(f2::Features.Features002; labelthresholds::LabelThresholds=defaultlabelthresholds, regrwinarr=nothing)
    pe = peaksbeforeregressiontargets(f2; labelthresholds=labelthresholds, regrwinarr=regrwinarr)
    @debug "gains of regression window: $([(rw, p.gain) for (rw, p) in pe])"
    labels, relativedist, pricediffs, priceix = ohlcvlabels(Ohlcv.dataframe(f2.ohlcv).pivot, pe["combi"])
    return labels, relativedist, pricediffs, priceix
end

function ohlcvlabels(prices::Vector{T}, pe::PriceExtreme) where {T<:AbstractFloat}
    pricediffs = zeros(Float32, length(prices))
    priceix = zeros(Int32, length(prices))
    pix = firstindex(pe.peakix)
    for ix in eachindex(prices)  # prepare priceix with the next relevant peak index within prices
        if (ix >= abs(pe.peakix[pix]) && (pix < lastindex(pe.peakix)))
            pix = pix + 1
            priceix[ix] = pe.peakix[pix]
        elseif (pix <= lastindex(pe.peakix)) && (ix <= abs(pe.peakix[pix]))
            priceix[ix] = pe.peakix[pix]
        else  # ix > abs(pe.peakix[pix])
            priceix[ix] = -sign(pe.peakix[pix]) * lastindex(priceix)
        end
        pricediffs[ix] = prices[abs(priceix[ix])]  - prices[ix]
    end
    relativedist = relativedistances(prices, pricediffs, priceix, false)
    labels = getlabels(relativedist, pe.labelthresholds)
    return labels, relativedist, pricediffs, priceix
end


function fakef2fromarrays(prices::Vector{T}, regressiongradients::Vector{Vector{T}}) where {T<:AbstractFloat}
    ohlcv = Ohlcv.defaultohlcv("BTC")
    Ohlcv.setdataframe!(ohlcv, DataFrame(opentime=zeros(DateTime, length(prices)), open=prices, high=prices, low=prices, close=prices, basevolume=prices, pivot=prices))
    regr = Dict()
    for window in eachindex(regressiongradients)
        regr[window] = Features.Features002Regr(regressiongradients[window], [1.0f0], [1.0f0], Features.regressionextremesix!(nothing, regressiongradients[window], 1))
    end
    f2 = Features.Features002(ohlcv, regr, Dict(1 =>[1.0f0]), fakef2fromarrays, firstindex(prices), lastindex(prices), 0)
    return f2
end


function loaddata(ohlcv, labelthresholds)
    println("loaddata ohlcv")
    println("$(EnvConfig.now()) start generating features002")
    f2 = Features.Features002(ohlcv)
    println("$(EnvConfig.now()) start generating features003")
    lookbackperiods = 11  # == using the last 12 concatenated regression windows
    f3 = Features.Features003(f2, lookbackperiods)
    println("$(EnvConfig.now()) start generating peaksbeforeregressiontargets")
    pe = Targets.peaksbeforeregressiontargets(f2; labelthresholds=labelthresholds, regrwinarr=nothing)
    return f3, pe
end

#region FixedDistanceGain
emptyfdgdf() = DataFrame(Dict(:opentime=>DateTime[], :pivot=>Float32[], :label=>String[], :longopen=>Bool[], :longhold=>Bool[], :shortopen=>Bool[], :shorthold=>Bool[], :minix=>UInt32[], :maxix=>UInt32[], :minreldiff=>Float32[], :maxreldiff=>Float32[]))

"""
Provides 4 independent binary targets
- longopen if label threshold `thres.longopen` is exceeded within the next `window` minutes
- longhold if label threshold `thres.longhold` is not undercut within the next `window` minutes
- shorthold if label threshold `thres.shorthold` is not exceeded within the next `window` minutes
- shortopen if label threshold `thres.shortopen` is undercut within the next `window` minutes
"""
mutable struct FixedDistanceGain <: AbstractTargets
    window::Int # in minutes
    thres::LabelThresholds
    ohlcv::Union{OhlcvData, Nothing}
    df::Union{DataFrame, Nothing}
    function FixedDistanceGain(window, thres)
        fdg = new(window, thres, nothing, nothing)
        return fdg
    end
end

uniquelabels(fdg::FixedDistanceGain) = [string(tl) for tl in Targets.uniquelabels()]

function setbase!(fdg::FixedDistanceGain, ohlcv::Ohlcv.OhlcvData)
    fdg.ohlcv = ohlcv
    fdg.df = DataFrame()
    supplement!(fdg)
end

function removebase!(fdg::FixedDistanceGain)
    fdg.ohlcv = nothing
    fdg.df = nothing
end

function supplement!(fdg::FixedDistanceGain)
    if isnothing(fdg.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in fdg - nothing to supplement")
        return
    end
    odf = Ohlcv.dataframe(fdg.ohlcv)
    piv = odf[!, :pivot]
    if length(piv) > 0
        size(fdg.df, 1) > 0 && @assert fdg.df[begin, :opentime] == odf[begin, :opentime] "$(fdg.df[begin, :opentime]) != $(odf[begin, :opentime])"
        startix = max(firstindex(piv), firstindex(piv) + size(fdg.df, 1) - fdg.window + 1)
        # len(piv) = 10, len(fdg)=5, window = 3 --> startix = 1+5-3+1=4
        # recalc the last (window-1) rows due to new ohlcv max in last window element
        pivnew = view( piv, startix:lastindex(piv))
        pvlen = length(pivnew)
        if pvlen > 0
            deltalen = length(piv) - pvlen
            dfnew = DataFrame()
            maxix = zeros(UInt32, pvlen)
            minix = zeros(UInt32, pvlen)
            maxreldiff = zeros(Float32, pvlen)
            minreldiff = zeros(Float32, pvlen)
            for ix in eachindex(pivnew)
                maxix[ix] = ix == lastindex(pivnew) ? ix : argmax(view(pivnew, ix+1:min(ix+1 + fdg.window - 1, lastindex(pivnew)))) + ix
                minix[ix] = ix == lastindex(pivnew) ? ix : argmin(view(pivnew, ix+1:min(ix+1 + fdg.window - 1, lastindex(pivnew)))) + ix
                minreldiff[ix] = (pivnew[minix[ix]] - pivnew[ix]) / pivnew[ix]
                maxreldiff[ix] = (pivnew[maxix[ix]] - pivnew[ix]) / pivnew[ix]
            end
            dfnew[!, :minreldiff] = minreldiff
            dfnew[!, :maxreldiff] = maxreldiff
            dfnew[!, :longopen] = dfnew[!, :maxreldiff] .>= fdg.thres.longopen
            dfnew[!, :longhold] = dfnew[!, :minreldiff] .>= fdg.thres.longhold
            dfnew[!, :shortopen] = dfnew[!, :minreldiff] .<= fdg.thres.shortopen
            dfnew[!, :shorthold] = dfnew[!, :maxreldiff] .<= fdg.thres.shorthold
            dfnew[!, :label] .= "ignore"
            for ix in eachindex(pivnew)
                if (maxix[ix] < minix[ix]) || (dfnew[ix, :maxreldiff] > 0f0)
                    if dfnew[ix, :longopen]
                        dfnew[ix, :label] = "longopen"
                    elseif (ix > firstindex(pivnew)) && (dfnew[ix-1, :label] in ["longopen", "longhold"])  # longhold can only follow longopen or longhold
                        dfnew[ix, :label] = dfnew[ix, :longhold] ? "longhold" : "longclose"
                    end
                end
                if (maxix[ix] > minix[ix]) || (dfnew[ix, :minreldiff] < 0f0)
                    if dfnew[ix, :shortopen]
                        dfnew[ix, :label] = "shortopen"
                    elseif (ix > firstindex(pivnew)) && (dfnew[ix-1, :label] in ["shortopen", "shorthold"])  # shorthold can only follow shortopen or shorthold
                        dfnew[ix, :label] = dfnew[ix, :shorthold] ? "shorthold" : "shortclose"
                    end
                end
            end
            dfnew[!, :opentime] = odf[startix:lastindex(piv), :opentime]
            dfnew[!, :maxix] = maxix .+ deltalen
            dfnew[!, :minix] = minix .+ deltalen
            dfnew[!, :pivot] = pivnew
        end
        fdg.df = deltalen > 0 ? vcat(fdg.df[begin:startix-1, :], dfnew) : dfnew
    end
end

function timerangecut!(fdg::FixedDistanceGain)
    if isnothing(fdg.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in fdg - no time range to cut")
        return
    end
    # cut at start requires maxix correction, cut at end requires recalculation of last window elements
    startdt = Ohlcv.dataframe(fdg.ohlcv)[begin, :opentime]
    startix = Ohlcv.rowix(fdg.df[!, :opentime], startdt)
    startdeltaix = startix - firstindex(fdg.df[!, :opentime])
    enddt = Ohlcv.dataframe(fdg.ohlcv)[end, :opentime]
    endix = Ohlcv.rowix(fdg.df[!, :opentime], enddt)
    enddeltaix = lastindex(fdg.df[!, :opentime]) - endix
    endix = enddeltaix > 0 ? endix - fdg.window + 1 : endix
    fdg.df = fdg.df[startix:endix, :]
    if startdeltaix > 0
        fdg.df[!, :maxix] .-= startdeltaix
    end
    supplement!(fdg)
end

describe(fdg::FixedDistanceGain) = "$(typeof(fdg))_$(fdg.window)_label-thresholds=(longopen=$(fdg.thres.longopen),longhold=$(fdg.thres.longhold),shorthold=$(fdg.thres.shorthold),shortopen=$(fdg.thres.shortopen))"
firstrowix(fdg::FixedDistanceGain)::Int = isnothing(fdg.df) ? 1 : (size(fdg.df, 1) > 0 ? firstindex(fdg.df[!, 1]) : 1)
lastrowix(fdg::FixedDistanceGain)::Int = isnothing(fdg.df) ? 0 : (size(fdg.df, 1) > 0 ? lastindex(fdg.df[!, 1]) : 0)

"returns a dataframe with binary volume columns :longopen, :longhold, :shorthold, :shortopen"
function df(fdg::FixedDistanceGain, firstix::Integer=firstrowix(fdg), lastix::Integer=lastrowix(fdg))::AbstractDataFrame
    return isnothing(fdg.df) ? emptyfdgdf() : view(fdg.df, firstix:lastix, :)
end

df(fdg::FixedDistanceGain, startdt::DateTime, enddt::DateTime) = df(fdg, Ohlcv.rowix(fdg.df[!, :opentime], startdt), Ohlcv.rowix(fdg.df[!, :opentime], enddt))
longopenbinarytargets(fdg::FixedDistanceGain, startdt::DateTime, enddt::DateTime) = [lb ? "longopen" : "longclose" for lb in df(fdg, startdt, enddt)[!, :longopen]]

function labels(fdg::FixedDistanceGain, firstix::Integer=firstrowix(fdg), lastix::Integer=lastrowix(fdg))::AbstractVector
    return isnothing(fdg.df) ? [] : fdg.df[firstix:lastix, :label]
end

labels(fdg::FixedDistanceGain, startdt::DateTime, enddt::DateTime) = labels(fdg, Ohlcv.rowix(fdg.df[!, :opentime], startdt), Ohlcv.rowix(fdg.df[!, :opentime], enddt))

function relativegain(fdg::FixedDistanceGain, firstix::Integer=firstrowix(fdg), lastix::Integer=lastrowix(fdg))::AbstractVector
    return isnothing(fdg.df) ? [] : fdg.df[firstix:lastix, :maxreldiff]
end

relativegain(fdg::FixedDistanceGain, startdt::DateTime, enddt::DateTime) = relativegain(fdg, Ohlcv.rowix(fdg.df[!, :opentime], startdt), Ohlcv.rowix(fdg.df[!, :opentime], enddt))

function relativeloss(fdg::FixedDistanceGain, firstix::Integer=firstrowix(fdg), lastix::Integer=lastrowix(fdg))::AbstractVector
    return isnothing(fdg.df) ? [] : fdg.df[firstix:lastix, :minreldiff]
end

relativeloss(fdg::FixedDistanceGain, startdt::DateTime, enddt::DateTime) = relativeloss(fdg, Ohlcv.rowix(fdg.df[!, :opentime], startdt), Ohlcv.rowix(fdg.df[!, :opentime], enddt))

function Base.show(io::IO, fdg::FixedDistanceGain)
    println(io, "FixedDistanceGain fdg base=$(isnothing(fdg.ohlcv) ? "no ohlcv base" : fdg.ohlcv.base) window=$(fdg.window) label thresholds=$(thresholds(fdg.thres)) size(df)=$(size(fdg.df)) $(isnothing(fdg.df) ? "no df" : size(fdg.df, 1) > 0 ? "from $(isnothing(fdg.df) ? "no df" : fdg.df[begin, :opentime]) to $(isnothing(fdg.df) ? "no df" : fdg.df[end, :opentime]) " : "no time range ")")
    # (verbosity >= 3) && println(io, "Features005 cfgdf=$(f5.cfgdf)")
    # (verbosity >= 2) && println(io, "Features005 config=$(f5.cfgdf[!, :config])")
    println(io, "FixedDistanceGain ohlcv=$(fdg.ohlcv)")
end
#endregion FixedDistanceGain

#region TrendRegression
emptytrendregressiondf() = DataFrame(opentime=DateTime[], label=TradeLabel[], relgain=Float32[])

"""
Provides mutually exclusive trend labels and their relative gains.

`TrendRegression` assigns `longhold`, `shorthold`, or `allclose`
to each sample using cached `Features006` regression data.

Parameters:
- window: forward-looking regression window in minutes to check for trend continuation
- longthreshold: minimum relative gain (not percentage) to assign a `longhold` label
- shortthreshold: maximum relative loss (not percentage) to assign a `shorthold` label

Rules:
- `0 < window`
- `longthreshold > shortthreshold`

Approach:
- `TrendRegression` operates on an already prepared `Features006` instance.
- The caller must first configure and supplement `f6`, then call `setbase!(trd, f6)` or `supplement!(trd)`.
- `TrendRegression` does not modify `f6` and does not maintain its own OHLCV base.
- The backing no-offset regression columns must already exist in `Features.f6all(f6)` for both `_grad(window, 0)` and `_regry(window, 0)`.
- For the most recent samples where the forward row shift `window - 1` would exceed the available `fdfno` rows, TrendRegression reuses the most recent available cached grad/regry row.
- Assign 
    - `longopen` if the relative gain is above `longthreshold`, 
    - `shortopen` if the relative gain is below `shortthreshold`, and 
  - `allclose` otherwise.

"""
mutable struct TrendRegression <: AbstractTargets
    window::Int # in minutes
    longthreshold::Float32
    shortthreshold::Float32
    graddfnooffset::Int
    f6::Union{Features.Features006, Nothing}
    df::Union{DataFrame, Nothing}

    function TrendRegression(window, longthreshold, shortthreshold; f6=nothing)
        @assert 0 < window "condition violated: 0 < window=$(window)"
        @assert longthreshold > shortthreshold "condition violated: longthreshold=$(longthreshold) > shortthreshold=$(shortthreshold)"
        if !isnothing(f6)
            _trendregression_requiredfeatures(f6, window)
        end
        trd = new(window, longthreshold, shortthreshold, window - 1, f6, nothing)
        return trd
    end
end

function _trendregression_requiredfeatures(f6::Features.Features006, window::Int)
    requiredgrad = Features._grad(f6, window=window, offset=0)
    requiredregry = Features._regry(f6, window=window, offset=0)
    @assert requiredgrad in Features.f6all(f6) "TrendRegression requires $(requiredgrad) but found $(Features.f6all(f6)) in Features.f6all"
    @assert requiredregry in Features.f6all(f6) "TrendRegression requires $(requiredregry) but found $(Features.f6all(f6)) in Features.f6all"
    return requiredgrad, requiredregry
end

function _trendregression_cachedcolumns(trd::TrendRegression)
    @assert !isnothing(trd.f6) "TrendRegression cached-column lookup requires f6"
    gradfeature, regryfeature = _trendregression_requiredfeatures(trd.f6, trd.window)
    gradcolumn = Features.fdfnocol(trd.f6, gradfeature)
    regrycolumn = Features.fdfnocol(trd.f6, regryfeature)
    return gradcolumn, regrycolumn
end

function setbase!(trd::TrendRegression, ohlcv::Ohlcv.OhlcvData)
    throw(ArgumentError("TrendRegression requires setbase!(trd, f6::Features006); direct Ohlcv input is not supported"))
end

function setbase!(trd::TrendRegression, f6::Features.Features006)
    @assert !isnothing(Features.ohlcv(f6)) "TrendRegression requires Features006 to have an OHLCV base before setbase!(trd, f6)"
    @assert !isnothing(f6.fdfno) "TrendRegression requires Features006 to be supplemented before setbase!(trd, f6)"
    _trendregression_requiredfeatures(f6, trd.window)
    trd.f6 = f6
    trd.df = emptytrendregressiondf()
    supplement!(trd)
end

function removebase!(trd::TrendRegression)
    trd.f6 = nothing
    trd.df = nothing
end

function supplement!(trd::TrendRegression)
    if isnothing(trd.f6)
        (verbosity >= 2) && println("no Features006 found in TrendRegression - nothing to supplement")
        return
    end

    @assert !isnothing(trd.f6.fdfno) "TrendRegression requires Features006 to be supplemented before supplement!(trd)"
    @assert Features.issupplementedcurrent(trd.f6) "TrendRegression requires Features.supplement!(f6) to run after the latest ohlcv change and before supplement!(trd)"
    gradcolumn, regrycolumn = _trendregression_cachedcolumns(trd)
    @assert all(in(names(trd.f6.fdfno)), [gradcolumn, regrycolumn, "opentime"]) "TrendRegression requires f6.fdfno columns $(gradcolumn), $(regrycolumn), and opentime"

    if size(trd.f6.fdfno, 1) == 0
        trd.df = emptytrendregressiondf()
        return
    end

    targetlen = size(trd.f6.fdfno, 1)
    recalcstartix = 1
    prefixdf = emptytrendregressiondf()
    if !isnothing(trd.df) && (size(trd.df, 1) > 0)
        if (trd.df[begin, :opentime] == trd.f6.fdfno[begin, :opentime]) && (size(trd.df, 1) <= targetlen)
            recalcstartix = max(firstindex(trd.df[!, :opentime]), size(trd.df, 1) - trd.window + 1)
            prefixendix = recalcstartix - 1
            if prefixendix >= firstindex(trd.df[!, :opentime])
                prefixdf = copy(view(trd.df, firstindex(trd.df[!, :opentime]):prefixendix, :))
            end
        end
    end

    recalclen = targetlen - recalcstartix + 1
    targetot = copy(trd.f6.fdfno[recalcstartix:targetlen, :opentime])
    relgains = zeros(Float32, recalclen)
    targetlabels = fill(allclose, recalclen)

    for currentix in recalcstartix:targetlen
        remaining = targetlen - currentix + 1
        if remaining > 1
            featureix = min(currentix + trd.graddfnooffset, size(trd.f6.fdfno, 1))
            endregry = trd.f6.fdfno[featureix, regrycolumn]
            grad = trd.f6.fdfno[featureix, gradcolumn]
            relgains[currentix - recalcstartix + 1] = (Features.relativegain(endregry, grad, trd.window))
        end
        currentrelgain = relgains[currentix - recalcstartix + 1]
        targetlabels[currentix - recalcstartix + 1] = currentrelgain >= trd.longthreshold ? longopen :
                     currentrelgain <= trd.shortthreshold ? shortopen :
                                                  allclose
    end

    deltadf = DataFrame(opentime=targetot, label=targetlabels, relgain=relgains)
    trd.df = size(prefixdf, 1) > 0 ? vcat(prefixdf, deltadf) : deltadf
end

uniquelabels(trd::TrendRegression) = [longopen, shortopen, allclose]

function _trendregression_base(trd::TrendRegression)::String
    if isnothing(trd.f6) || isnothing(Features.ohlcv(trd.f6))
        return "Base?"
    end
    return Features.ohlcv(trd.f6).base
end

function _trendregression_dfstate(trd::TrendRegression)::String
    if isnothing(trd.df)
        return "no df"
    end
    if size(trd.df, 1) == 0
        return "empty df"
    end
    return "from $(trd.df[begin, :opentime]) to $(trd.df[end, :opentime])"
end

describe(trd::TrendRegression) = "$(typeof(trd))_$(_trendregression_base(trd))_window=$(trd.window)_longthreshold=$(trd.longthreshold)_shortthreshold=$(trd.shortthreshold)"
firstrowix(trd::TrendRegression)::Int = isnothing(trd.df) ? 1 : (size(trd.df, 1) > 0 ? firstindex(trd.df[!, 1]) : 1)
lastrowix(trd::TrendRegression)::Int = isnothing(trd.df) ? 0 : (size(trd.df, 1) > 0 ? lastindex(trd.df[!, 1]) : 0)

function df(trd::TrendRegression, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractDataFrame
    return isnothing(trd.df) ? emptytrendregressiondf() : view(trd.df, firstix:lastix, :)
end

df(trd::TrendRegression, startdt::DateTime, enddt::DateTime) = df(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

labelbinarytargets(trd::TrendRegression, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labels(trd, firstix, lastix) .== label
labelbinarytargets(trd::TrendRegression, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelbinarytargets(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

labelrelativegain(trd::TrendRegression, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labelbinarytargets(trd, label, firstix, lastix) .* relativegain(trd, firstix, lastix)
labelrelativegain(trd::TrendRegression, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelrelativegain(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

labels(trd::TrendRegression, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractVector = isnothing(trd.df) ? TradeLabel[] : view(trd.df, firstix:lastix, :label)
labels(trd::TrendRegression, startdt::DateTime, enddt::DateTime) = labels(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

relativegain(trd::TrendRegression, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractVector = isnothing(trd.df) ? Float32[] : view(trd.df, firstix:lastix, :relgain)
relativegain(trd::TrendRegression, startdt::DateTime, enddt::DateTime) = relativegain(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

function Base.show(io::IO, trd::TrendRegression)
    println(io, "TrendRegression targets base=$(_trendregression_base(trd)) window=$(trd.window) longthreshold=$(trd.longthreshold) shortthreshold=$(trd.shortthreshold) $(_trendregression_dfstate(trd))")
    println(io, "TrendRegression f6=$(trd.f6)")
end


#endregion TrendRegression

#region Trend04

const _trend04diag_enabled = Ref(false)
const _trend04diag_counts = Dict{String, Int}()

"""
Enable or disable Trend04 diagnostics.

When enabled, Trend04 internals collect lightweight counters about hold candidate
acceptance/rejection paths to support root-cause analysis.
"""
function enable_trend04_diagnostics!(enabled::Bool=true)
    _trend04diag_enabled[] = enabled
    return enabled
end

"""Reset Trend04 diagnostic counters."""
function reset_trend04_diagnostics!()
    empty!(_trend04diag_counts)
    return _trend04diag_counts
end

"""Return a copy of Trend04 diagnostic counters."""
trend04_diagnostics() = Dict(_trend04diag_counts)

function _trend04diaginc!(key::AbstractString)
    if _trend04diag_enabled[]
        _trend04diag_counts[key] = get(_trend04diag_counts, key, 0) + 1
    end
    return nothing
end


"""
Provides mutually exclusive trend labels and their relative gains.

`Trend04` assigns `longopen`, `longhold`, `shortopen`, `shorthold`, or `allclose`
to each sample using forward-looking price behavior within `maxwindow`.

Rules:
- `0 <= minwindow < maxwindow`
- `thres.shortopen <= thres.shorthold <= thres.longhold <= thres.longopen`

Buy labels:
- A `longopen` / `shortopen` segment starts from a local directional extreme and
  must reach the corresponding buy threshold within `maxwindow`.
- A buy segment must span at least `minwindow` samples.
- Brief opposite excursions are tolerated for buy segments as long as they stay
  shorter than `minwindow`.
- A hold segment can later be promoted into a new buy sub-segment if a fresh
  local restart again satisfies the buy rule.

Hold labels:
- `longhold` / `shorthold` only extend an existing same-direction buy trend.
- Hold behavior controls acceptance for hold-labeled samples:
    - `:within_maxwindow`: from the selected hold anchor to the current sample,
        the hold threshold must be met within `maxwindow`, and the current
        segment endpoint must be the directional extreme.
    - `:beyond_maxwindow`: same as above, but without the `maxwindow` upper
        bound on anchor-to-current span.
    - `:no_hold`: hold labels are disabled; non-buy samples fall back to
        `allclose`.
- Brief opposite excursions are tolerated for hold segments as long as they stay
  shorter than `minwindow`.
- Hold anchor mode controls which buy reference is used for hold-threshold checks:
    - `:entry_anchor`: use the original buy-entry anchor of the active
        buy/hold segment.
    - `:last_buy_anchor` (default): use the most recent buy-labeled sample that
        precedes the hold continuation. The 3 hold behaviors above are applied
        for this anchor mode.

Fallback:
- `allclose` is assigned whenever neither a valid buy nor a valid hold condition
  is satisfied.
"""
mutable struct Trend04 <: AbstractTargets
    minwindow::Int # in minutes
    maxwindow::Int # in minutes
    holdanchormode::HoldAnchorMode # entry_anchor or last_buy_anchor (default)
    holdbehaviormode::HoldBehaviorMode # within_maxwindow, beyond_maxwindow, no_hold
    thres::LabelThresholds
    ohlcv::Union{OhlcvData, Nothing}
    df::Union{DataFrame, Nothing}

    function Trend04(minwindow, maxwindow, thres; holdanchormode=last_buy_anchor, holdbehaviormode=within_maxwindow)
        holdanchormode_parsed = _parse_holdanchormode(holdanchormode)
        holdbehaviormode_parsed = _parse_holdbehaviormode(holdbehaviormode)
        @assert 0 <= minwindow < maxwindow "condition violated: 0 <= minwindow=$(minwindow) < maxwindow=$(maxwindow)"
        @assert thres.shortopen <= thres.shorthold <= thres.longhold <= thres.longopen "condition violated: thres.shortopen=$(thres.shortopen) <= thres.shorthold=$(thres.shorthold) <= thres.longhold=$(thres.longhold) <= fdg.thres.longopen=$(thres.longopen)"
        @assert (holdanchormode_parsed == last_buy_anchor) || (holdbehaviormode_parsed == within_maxwindow) "holdbehaviormode=$(holdbehaviormode_parsed) is only supported with holdanchormode=last_buy_anchor"
        trd = new(minwindow, maxwindow, holdanchormode_parsed, holdbehaviormode_parsed, thres, nothing, nothing)
        return trd
    end
end

@inline _parse_holdanchormode(mode::HoldAnchorMode)::HoldAnchorMode = mode
function _parse_holdanchormode(mode::Symbol)::HoldAnchorMode
    mode == :entry_anchor && return entry_anchor
    mode == :last_buy_anchor && return last_buy_anchor
    throw(ArgumentError("unsupported holdanchormode=$(mode), expected entry_anchor or last_buy_anchor"))
end
_parse_holdanchormode(mode::AbstractString)::HoldAnchorMode = _parse_holdanchormode(Symbol(mode))

@inline _parse_holdbehaviormode(mode::HoldBehaviorMode)::HoldBehaviorMode = mode
function _parse_holdbehaviormode(mode::Symbol)::HoldBehaviorMode
    mode == :within_maxwindow && return within_maxwindow
    mode == :beyond_maxwindow && return beyond_maxwindow
    mode == :no_hold && return no_hold
    throw(ArgumentError("unsupported holdbehaviormode=$(mode), expected within_maxwindow, beyond_maxwindow or no_hold"))
end
_parse_holdbehaviormode(mode::AbstractString)::HoldBehaviorMode = _parse_holdbehaviormode(Symbol(mode))

function setbase!(trd::Trend04, ohlcv::Ohlcv.OhlcvData)
    trd.ohlcv = ohlcv
    trd.df = DataFrame()
    supplement!(trd)
end

function removebase!(trd::Trend04)
    trd.ohlcv = nothing
    trd.df = nothing
end

function _fillsegment!(labels, relix, endix, piv=nothing, trd=nothing)
    startix = relix[endix]
    if (endix > firstindex(labels)) && (labels[endix - 1] == labels[endix]) && (relix[endix - 1] == relix[endix])
        return
    end
    if labels[endix] == longhold
        if labels[startix] != longhold
            startix = startix + 1
        end
    elseif labels[endix] == shorthold
        if labels[startix] != shorthold
            startix = startix + 1
        end
    end
    if !isnothing(trd)
        startix = max(startix, endix - trd.maxwindow + 1)
    end

    if !isnothing(piv) && !isnothing(trd) && (labels[endix] in (longhold, shorthold))
        for ix in startix:(endix-1)
            labels[ix] = labels[endix]
            relix[ix] = relix[endix]
        end
        return
    end

    for ix in startix:(endix-1)
        labels[ix] = labels[endix]
        relix[ix] = relix[endix]
    end
end

"forward looking relative difference from ix to endix"
_reldiff(piv, ix, endix) = (piv[endix] - piv[ix]) / piv[ix]

@inline _trendside(label::TradeLabel)::Symbol = (label in (longopen, longhold)) ? :long : ((label in (shortopen, shorthold)) ? :short : :close)
@inline _buylabel(side::Symbol)::TradeLabel = side == :long ? longopen : shortopen
@inline _holdlabel(side::Symbol)::TradeLabel = side == :long ? longhold : shorthold
@inline _oppositebuylabel(side::Symbol)::TradeLabel = side == :long ? shortopen : longopen
@inline _holdname(side::Symbol)::String = side == :long ? "longhold" : "shorthold"
@inline _buyname(side::Symbol)::String = side == :long ? "longopen" : "shortopen"

@inline _is_reversal(rd::Real, side::Symbol)::Bool = side == :long ? (rd < 0) : (rd > 0)
@inline _hold_reached(rd::Real, trd::Trend04, side::Symbol)::Bool = side == :long ? (rd >= trd.thres.longhold) : (rd <= trd.thres.shorthold)
@inline _opposite_hold_break(rd::Real, trd::Trend04, side::Symbol)::Bool = side == :long ? (rd <= trd.thres.shorthold) : (rd >= trd.thres.longhold)
@inline _buy_threshold_met(rd::Real, trd::Trend04, side::Symbol)::Bool = side == :long ? (rd >= trd.thres.longopen) : (rd <= trd.thres.shortopen)
@inline _preserves_hold_across_micro_peak(rd::Real, trd::Trend04, side::Symbol)::Bool = side == :long ? (rd >= trd.thres.shorthold) : (rd <= trd.thres.longhold)
@inline _is_further_extreme(endval::Real, refval::Real, side::Symbol; strict::Bool=false)::Bool = side == :long ? (strict ? (endval > refval) : (endval >= refval)) : (strict ? (endval < refval) : (endval <= refval))
@inline _is_local_start_extreme(piv, ix::Int, endix::Int, side::Symbol)::Bool = side == :long ? (piv[ix] == minimum(view(piv, ix:endix))) : (piv[ix] == maximum(view(piv, ix:endix)))
@inline _is_anchor_extreme(piv, anchorix::Int, endix::Int, side::Symbol)::Bool = side == :long ? (piv[anchorix] == minimum(view(piv, anchorix:endix))) : (piv[anchorix] == maximum(view(piv, anchorix:endix)))
@inline _is_segment_end_extreme(piv, startix::Int, endix::Int, side::Symbol)::Bool = side == :long ? (piv[endix] == maximum(view(piv, startix:endix))) : (piv[endix] == minimum(view(piv, startix:endix)))

@inline function _threshold_reached(rd::Real, trd::Trend04, side::Symbol, thresholdkind::Symbol)::Bool
    if thresholdkind == :buy
        return _buy_threshold_met(rd, trd, side)
    elseif thresholdkind == :hold
        return _hold_reached(rd, trd, side)
    end
    throw(ArgumentError("unsupported thresholdkind=$(thresholdkind); expected :buy or :hold"))
end

function _segment_threshold_met(piv, startix::Int, endix::Int, trd::Trend04, side::Symbol, thresholdkind::Symbol)::Bool
    (startix < firstindex(piv) || startix > endix) && return false
    span = endix - startix + 1
    (span < trd.minwindow || span > trd.maxwindow) && return false
    rd = _reldiff(piv, startix, endix)
    return _is_local_start_extreme(piv, startix, endix, side) &&
           _is_segment_end_extreme(piv, startix, endix, side) &&
           _threshold_reached(rd, trd, side, thresholdkind)
end

function _anchor_threshold_met(piv, anchorix::Int, endix::Int, trd::Trend04, side::Symbol, thresholdkind::Symbol)::Bool
    (anchorix < firstindex(piv) || anchorix > endix) && return false
    span = endix - anchorix + 1
    (span < trd.minwindow || span > trd.maxwindow) && return false
    return _is_anchor_extreme(piv, anchorix, endix, side) &&
           _threshold_reached(_reldiff(piv, anchorix, endix), trd, side, thresholdkind)
end

function _crosscheck_buy_anchor(labels, relix_arr, lss::Int, prev_same_side_hold::Bool)::Int
    anchor = relix_arr[lss]
    if prev_same_side_hold
        holdix = lss - 1
        prevbuyix = relix_arr[holdix]
        anchor = min(anchor, holdix, prevbuyix)
        if firstindex(labels) <= prevbuyix <= lastindex(labels)
            anchor = min(anchor, relix_arr[prevbuyix])
        end
    end
    return anchor
end

function _crosscheck_reproduces_locally(trd::Trend04, sampleix::Int, expectedlabel::TradeLabel)::Bool
    if isnothing(trd.ohlcv) || isnothing(trd.df)
        return true
    end
    n = size(trd.df, 1)
    if !(firstindex(trd.df[!, :label]) <= sampleix <= lastindex(trd.df[!, :label]))
        return true
    end

    startix = max(firstindex(trd.df[!, :label]), sampleix - trd.maxwindow + 1)
    endix = min(lastindex(trd.df[!, :label]), sampleix + trd.maxwindow)
    localdf = copy(Ohlcv.dataframe(trd.ohlcv)[startix:endix, :])
    localohlcv = Ohlcv.defaultohlcv(trd.ohlcv.base)
    Ohlcv.setdataframe!(localohlcv, localdf)

    localtrd = Trend04(trd.minwindow, trd.maxwindow, trd.thres; holdanchormode=trd.holdanchormode, holdbehaviormode=trd.holdbehaviormode)
    setbase!(localtrd, localohlcv)
    localsampleix = sampleix - startix + 1
    return localtrd.df[localsampleix, :label] == expectedlabel
end

@inline _effective_holdbehaviormode(trd::Trend04)::HoldBehaviorMode = trd.holdanchormode == last_buy_anchor ? trd.holdbehaviormode : within_maxwindow

@inline function _hold_anchorix(labels, relix, ix::Int, trd::Trend04, buylabel::TradeLabel)::Int
    if labels[ix] == buylabel
        return relix[ix]
    end
    buyix = relix[ix]
    if trd.holdanchormode == last_buy_anchor
        return buyix
    end
    return relix[buyix]
end

function _current_hold_threshold_met(piv, anchorix::Int, endix::Int, trd::Trend04, side::Symbol; enforce_maxwindow::Bool=true)::Bool
    (anchorix < firstindex(piv) || anchorix > endix) && return false
    span = endix - anchorix + 1
    span < trd.minwindow && return false
    enforce_maxwindow && (span > trd.maxwindow) && return false
    rd = _reldiff(piv, anchorix, endix)
    return _is_segment_end_extreme(piv, anchorix, endix, side) &&
           _threshold_reached(rd, trd, side, :hold)
end

function _hold_continuation_allowed(piv, anchorix::Int, endix::Int, trd::Trend04, side::Symbol)::Bool
    holdmode = _effective_holdbehaviormode(trd)
    holdmode == no_hold && return false
    if holdmode == beyond_maxwindow
        return _current_hold_threshold_met(piv, anchorix, endix, trd, side; enforce_maxwindow=false)
    end
    return _current_hold_threshold_met(piv, anchorix, endix, trd, side; enforce_maxwindow=true)
end

function _continuation_anchorix(piv, startix::Int, endix::Int, side::Symbol)::Int
    startix > endix && return endix
    searchrange = startix:endix
    if side == :long
        _, minrelix = findmin(view(piv, searchrange))
        return first(searchrange) + minrelix - 1
    else
        _, maxrelix = findmax(view(piv, searchrange))
        return first(searchrange) + maxrelix - 1
    end
end

function _reversal_anchorix(piv, holdrelix::Int, endix::Int, side::Symbol)::Int
    searchrange = holdrelix:endix
    if side == :long
        _, maxrelix = findmax(view(piv, searchrange))
        return first(searchrange) + maxrelix - 1
    else
        _, minrelix = findmin(view(piv, searchrange))
        return first(searchrange) + minrelix - 1
    end
end

function _last_valid_segment_end(piv, anchorix::Int, tailend::Int, trd::Trend04, side::Symbol, thresholdkind::Symbol)
    upper = min(lastindex(piv), tailend)
    for ix in upper:-1:anchorix
        if _segment_threshold_met(piv, anchorix, ix, trd, side, thresholdkind)
            return ix
        end
    end
    return nothing
end

function _trim_buy_tail!(piv, labels, relix, anchorix::Int, tailend::Int, trd::Trend04, side::Symbol)
    (tailend < anchorix) && return nothing
    lastvalidix = _last_valid_segment_end(piv, anchorix, tailend, trd, side, :buy)
    trimstart = isnothing(lastvalidix) ? anchorix : (lastvalidix + 1)
    trimstart > tailend && return nothing

    samelabels = side == :long ? (longopen, longhold) : (shortopen, shorthold)
    fillrelix = isnothing(lastvalidix) ? anchorix : lastvalidix
    for ix in trimstart:tailend
        if labels[ix] in samelabels
            labels[ix] = allclose
            relix[ix] = fillrelix
        end
    end
    return nothing
end

function _opposite_buy_ok(piv, newix::Int, endix::Int, trd::Trend04, side::Symbol)::Bool
    oppositeside = side == :long ? :short : :long
    rd = _reldiff(piv, newix, endix)
    end_is_extreme = oppositeside == :long ? (piv[endix] == maximum(view(piv, newix:endix))) : (piv[endix] == minimum(view(piv, newix:endix)))
    return _buy_threshold_met(rd, trd, oppositeside) && end_is_extreme
end

function _handle_trend_reversal!(piv, labels, relix, trd::Trend04, ix::Int, endix::Int, side::Symbol)
    buylabel = _buylabel(side)
    holdlabel = _holdlabel(side)
    holdname = _holdname(side)
    holdrelix = (labels[ix] == buylabel) ? ix : relix[ix]
    anchorix = _hold_anchorix(labels, relix, ix, trd, buylabel)

    holdcandidate = _hold_continuation_allowed(piv, anchorix, endix, trd, side)

    _trend04diaginc!("cand." * holdname * ".reversal")
    if holdcandidate
        _trend04diaginc!("acc." * holdname * ".reversal")
        labels[endix] = holdlabel
        relix[endix] = holdrelix
        _fillsegment!(labels, relix, endix, piv, trd)
        return
    end

    _trend04diaginc!("rej." * holdname * ".reversal.threshold")
    newix = _reversal_anchorix(piv, holdrelix, endix, side)
    opposite_span = endix - newix + 1
    opposite_buy_ok = _opposite_buy_ok(piv, newix, endix, trd, side)

    if (opposite_span >= trd.minwindow) && opposite_buy_ok
        _trim_buy_tail!(piv, labels, relix, anchorix, newix - 1, trd, side)
        labels[endix] = _oppositebuylabel(side)
        relix[endix] = newix
        _fillsegment!(labels, relix, endix)
    elseif opposite_buy_ok && (opposite_span < trd.minwindow)
        transient_key = side == :long ? "transient.micro.shortpeak.from_long" : "transient.micro.longpeak.from_short"
        acc_key = side == :long ? ("acc." * holdname * ".from_micro_shortpeak") : ("acc." * holdname * ".from_micro_longpeak")
        _trend04diaginc!(transient_key)
        if _preserves_hold_across_micro_peak(_reldiff(piv, holdrelix, endix), trd, side) && holdcandidate
            _trend04diaginc!(acc_key)
            labels[endix] = holdlabel
            relix[endix] = holdrelix
            _fillsegment!(labels, relix, endix, piv, trd)
        else
            labels[endix] = allclose
            relix[endix] = newix
        end
    else
        labels[endix] = allclose
        relix[endix] = newix
    end
end

function _handle_trend_continuation!(piv, labels, relix, trd::Trend04, ix::Int, endix::Int, side::Symbol)
    buylabel = _buylabel(side)
    holdlabel = _holdlabel(side)
    buyname = _buyname(side)
    holdname = _holdname(side)

    if labels[ix] == holdlabel
        anchorix = _hold_anchorix(labels, relix, ix, trd, buylabel)
        localstartix = _continuation_anchorix(piv, ix, endix, side)
        canpromotebuy = _segment_threshold_met(piv, anchorix, endix, trd, side, :buy) &&
                        _segment_threshold_met(piv, localstartix, endix, trd, side, :buy)
        cancontinuehold = _hold_continuation_allowed(piv, anchorix, endix, trd, side)

        _trend04diaginc!("cand." * holdname * ".from_" * holdname)
        if canpromotebuy
            _trend04diaginc!("rej." * holdname * ".promoted_" * buyname)
            labels[endix] = buylabel
            relix[endix] = localstartix
            _fillsegment!(labels, relix, endix)
        elseif cancontinuehold
            _trend04diaginc!("acc." * holdname * ".from_" * holdname)
            labels[endix] = holdlabel
            relix[endix] = relix[ix]
            _fillsegment!(labels, relix, endix, piv, trd)
        else
            _trend04diaginc!("rej." * holdname * ".from_" * holdname * ".threshold")
            labels[endix] = allclose
            relix[endix] = ix + 1
            _fillsegment!(labels, relix, endix)
        end
    else
        anchorix = relix[ix]
        # A buy segment may only continue on a genuinely new directional extreme.
        # Using a strict comparison avoids flat plateaus keeping longopen/shortopen alive
        # for too long on real BTC data.
        cancontinuebuy = _segment_threshold_met(piv, anchorix, endix, trd, side, :buy)
        cancontinuehold = _hold_continuation_allowed(piv, anchorix, endix, trd, side)

        _trend04diaginc!("cand." * holdname * ".from_" * buyname)
        if cancontinuebuy
            _trend04diaginc!("rej." * holdname * ".continues_" * buyname)
            labels[endix] = buylabel
            relix[endix] = relix[ix]
            _fillsegment!(labels, relix, endix)
        elseif cancontinuehold
            _trend04diaginc!("acc." * holdname * ".from_" * buyname)
            labels[endix] = holdlabel
            relix[endix] = ix
            _fillsegment!(labels, relix, endix, piv, trd)
        else
            _trend04diaginc!("rej." * holdname * ".from_" * buyname * ".threshold")
            _trim_buy_tail!(piv, labels, relix, anchorix, endix - 1, trd, side)
            labels[endix] = allclose
            relix[endix] = ix + 1
            _fillsegment!(labels, relix, endix)
        end
    end
end

function _apply_trend_side!(piv, labels, relix, trd::Trend04, ix::Int, endix::Int, side::Symbol)
    if _is_reversal(_reldiff(piv, ix, endix), side)
        _handle_trend_reversal!(piv, labels, relix, trd, ix, endix, side)
    else
        _handle_trend_continuation!(piv, labels, relix, trd, ix, endix, side)
    end
    return nothing
end

"true if a long continuation from the same anchor is monotonic at endix"

"""
Updates trd.df[maxbackix:endix, [:label, :relix]] based on the backtrace to:
- find a connecting buy segment until maxbackix
  - to connect a close segment
  - to connect a hold segment
  - to extend the buy segment
- establish a new buy segment if it exceeds thresholds and span more or equal minwindow samples
- fall back to default close segment
"""
function _filltrendanchor!(trd::Trend04, maxbackix, endix)
    _trend04diaginc!("calls.filltrendanchor")
    piv = Ohlcv.dataframe(trd.ohlcv)[!, :pivot]
    labels = trd.df[!, :label]
    relix = trd.df[!, :relix]
    @assert length(piv) == length(labels) == length(relix)  "length mismatch: length(piv)=$(length(piv)) must equal length(labels)=$(length(labels)) and length(relix)=$(length(relix))"
    (maxbackix == endix) && return 
    #* relix contains row indices of global pivot and not of pivnew
    bestlongix = bestshortix = maxbackcloseix = endix
    labels[endix] = allclose
    for ix in (endix-1):-1:maxbackix
        span = endix - ix + 1
        if (labels[endix] == labels[ix] == labels[ix+1] == allclose) && (span >= trd.minwindow)
            maxbackcloseix = ix
            bestlongix = (_reldiff(piv, bestlongix, endix) < _reldiff(piv, ix, endix)) ? ix : bestlongix
            bestshortix = (_reldiff(piv, bestshortix, endix) > _reldiff(piv, ix, endix)) ? ix : bestshortix
        end
        side = _trendside(labels[ix])
        if side in (:long, :short)
            _apply_trend_side!(piv, labels, relix, trd, ix, endix, side)
            break # anchor found at continuation / hold / opposite trend, stop backtrace
        else
            @assert labels[ix] == allclose "unexpected label at ix=$(ix): labels[ix]=$(labels[ix]) expected=allclose=$(allclose)"
        end
    end
    if labels[endix] == allclose
        if (bestlongix < endix) || (bestshortix < endix) # it is ensured that (endix - bestix +1) >= minwindow for bestix because it is only updated if it is the case
            longgain = bestlongix < endix ? _reldiff(piv, bestlongix, endix) : -Inf
            shortgain = bestshortix < endix ? _reldiff(piv, bestshortix, endix) : Inf
            longcandidate = (longgain >= trd.thres.longopen) &&
                            ((endix - bestlongix + 1) <= trd.maxwindow) &&
                            (piv[bestlongix] == minimum(view(piv, bestlongix:endix)))
            shortcandidate = (shortgain <= trd.thres.shortopen) &&
                             ((endix - bestshortix + 1) <= trd.maxwindow) &&
                             (piv[bestshortix] == maximum(view(piv, bestshortix:endix)))

            if longcandidate && (!shortcandidate || (longgain >= abs(shortgain)))
                if piv[endix] == maximum(view(piv, bestlongix:endix))
                    labels[endix] = longopen
                    relix[endix] = bestlongix 
                    _fillsegment!(labels, relix, endix)
                else
                    labels[endix] = allclose
                    relix[endix] = maxbackcloseix
                end
            elseif shortcandidate
                if piv[endix] == minimum(view(piv, bestshortix:endix))
                    labels[endix] = shortopen
                    relix[endix] = bestshortix 
                    _fillsegment!(labels, relix, endix)
                else
                    labels[endix] = allclose
                    relix[endix] = maxbackcloseix
                end
            else
                relix[endix] = maxbackcloseix
            end
        else # no buy trend established, so it is allclose with best anchor as reference for next samples
            relix[endix] = maxbackcloseix  # is not used
        end
    end
    _trend04diaginc!("label." * string(labels[endix]))
end

function supplement!(trd::Trend04)
    if isnothing(trd.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in trd - nothing to supplement")
        return
    end
    odf = Ohlcv.dataframe(trd.ohlcv)
    piv = odf[!, :pivot]
    ot = odf[!, :opentime]
    if length(piv) > 0
        if size(trd.df, 1) > 0
            @assert trd.df[begin, :opentime] == ot[begin] "$(trd.df[begin, :opentime]) != $(ot[begin])"
        end
        startix = firstindex(piv) + size(trd.df, 1)
        dfnewlen = length(piv) - size(trd.df, 1)
        if dfnewlen > 0
            dfnew = DataFrame(relix=zeros(Int, dfnewlen), label=fill(allclose, dfnewlen), opentime=ot[startix:end])
            trd.df = vcat(trd.df, dfnew)
            lpct = -1
            for ix in startix:lastindex(trd.df, 1)
                pct = round(ix / lastindex(trd.df, 1) * 100)
                (verbosity >= 2) && (pct != lpct) && print("processed: $(pct)% ($ix of $(lastindex(trd.df, 1))))\r")
                # print("processed: $(pct)% ($ix of $(lastindex(trd.df, 1))))\r")
                lpct = pct
                maxbackix = max(firstindex(trd.df, 1), ix - trd.maxwindow + 1)
                _filltrendanchor!(trd, maxbackix, ix)
            end
            (verbosity >= 3) && println()
            @assert all(in.(trd.df[!, :label], Ref([longopen, longhold, shortopen, shorthold, allclose]))) "unique(labels)=$(unique(trd.df[!, :label]))"
        end
    end
end

uniquelabels(trd::Trend04) = [longopen, longhold, shortopen, shorthold, allclose]

function timerangecut!(trd::Trend04)
    if isnothing(trd.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in trd - no time range to cut")
        return
    end
    # cut at start requires maxix correction, cut at end requires recalculation of last maxwindow elements
    startdt = Ohlcv.dataframe(trd.ohlcv)[begin, :opentime]
    startix = Ohlcv.rowix(trd.df[!, :opentime], startdt)
    startdeltaix = startix - firstindex(trd.df[!, :opentime])
    enddt = Ohlcv.dataframe(trd.ohlcv)[end, :opentime]
    endix = Ohlcv.rowix(trd.df[!, :opentime], enddt)
    enddeltaix = lastindex(trd.df[!, :opentime]) - endix
    endix = enddeltaix > 0 ? endix - trd.maxwindow + 1 : endix
    trd.df = trd.df[startix:endix, :]
    if startdeltaix > 0
        trd.df[!, :relix] .-= startdeltaix
    end
    supplement!(trd)
end

describe(trd::Trend04) = "$(typeof(trd))_$(isnothing(trd.ohlcv) ? "Base?" : trd.ohlcv.base)_maxwindow=$(trd.maxwindow)_minwindow=$(trd.minwindow)_holdanchormode=$(trd.holdanchormode)_holdbehaviormode=$(trd.holdbehaviormode)_thresholds=(longopen=$(trd.thres.longopen)_longhold=$(trd.thres.longhold)_shorthold=$(trd.thres.shorthold)_shortopen=$(trd.thres.shortopen))"
firstrowix(trd::Trend04)::Int = isnothing(trd.df) ? 1 : (size(trd.df, 1) > 0 ? firstindex(trd.df[!, 1]) : 1)
lastrowix(trd::Trend04)::Int = isnothing(trd.df) ? 0 : (size(trd.df, 1) > 0 ? lastindex(trd.df[!, 1]) : 0)

# df(trd::Trend04, startdt::DateTime, enddt::DateTime) = df(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
# longopenbinarytargets(trd::Trend04, startdt::DateTime, enddt::DateTime) = [lb ? "longopen" : "longclose" for lb in df(trd, startdt, enddt)[!, :longopen]]
# shortopenbinarytargets(trd::Trend04, startdt::DateTime, enddt::DateTime) = [lb ? "shortopen" : "shortclose" for lb in df(trd, startdt, enddt)[!, :longopen]]

labelbinarytargets(trd::Trend04, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labels(trd, firstix, lastix) .== label
labelbinarytargets(trd::Trend04, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelbinarytargets(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

labelrelativegain(trd::Trend04, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labelbinarytargets(trd, label, firstix, lastix) .* relativegain(trd, firstix, lastix)
labelrelativegain(trd::Trend04, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelrelativegain(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

labels(trd::Trend04, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractVector = isnothing(trd.df) ? [] : view(trd.df, firstix:lastix, :label)
labels(trd::Trend04, startdt::DateTime, enddt::DateTime) = labels(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

function relativegain(trd::Trend04, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractVector 
    if isnothing(trd.df) || isnothing(trd.ohlcv)
        return zeros(Float32, 0)
    end
    piv = Ohlcv.dataframe(trd.ohlcv)[!, :pivot]
    relix = trd.df[!, :relix]
    @assert length(piv) == length(relix) "length mismatch: length(piv)=$(length(piv)) must equal length(relix)=$(length(relix))"
    reldiff = [_reldiff(piv, relix[ix], ix) for ix in firstix:lastix]
    return reldiff
end

relativegain(trd::Trend04, startdt::DateTime, enddt::DateTime) = relativegain(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

function Base.show(io::IO, trd::Trend04)
    println(io, "Trend04 targets base=$(isnothing(trd.ohlcv) ? "no ohlcv base" : trd.ohlcv.base) maxwindow=$(trd.maxwindow) holdanchormode=$(trd.holdanchormode) holdbehaviormode=$(trd.holdbehaviormode) label thresholds=$(thresholds(trd.thres)) $(isnothing(trd.df) ? "no df" : "from $(trd.df[begin, :opentime]) to $(trd.df[end, :opentime]) ")")
    println(io, "Trend04 ohlcv=$(trd.ohlcv)")
end

"""
    _max_consecutive_run(pivots, fromix, toix, refval, cmpfn) -> Int

Return the length of the longest consecutive run of indices `i in fromix:toix`
where `cmpfn(pivots[i], refval)` is true.  Used by `crosscheck(::Trend04, ...)`
to measure spike/plateau widths rather than distances from segment boundaries.
"""
function _max_consecutive_run(pivots::AbstractVector{<:AbstractFloat}, fromix::Int, toix::Int, refval::AbstractFloat, cmpfn)::Int
    max_run = 0
    cur_run = 0
    for i in fromix:toix
        if cmpfn(pivots[i], refval)
            cur_run += 1
            max_run = max(max_run, cur_run)
        else
            cur_run = 0
        end
    end
    return max_run
end

"""
Crosschecks a `Trend04` label vector against the Trend04 constraints and returns
list of detailed violations. Be aware to including trd.maxwindow samples before a segment to ensure reproducing a violation reported for a segment.

The function checks, for each labeled range:
- labels must be part of `uniquelabels(trd)`
- hold segments must be preceded by a buy segment of the same direction
- segment start/end price delta and span must satisfy label-specific thresholds
    and constraints
- long/short ranges must not continue for `maxwindow` samples without a new
  direction-consistent extreme (record high for long, record low for short)

Returns `Vector{String}` where an empty vector means valid.
"""
function crosscheck(trd::Trend04, labels::AbstractVector{<:TradeLabel}, pivots::AbstractVector{<:AbstractFloat})::Vector{String}
    issues = String[]
    n = length(labels)

    if n != length(pivots)
        push!(issues, "length mismatch: length(labels)=$(n) must equal length(pivots)=$(length(pivots))")
        return issues
    end
    if n == 0
        push!(issues, "empty inputs: length(labels)=0 and length(pivots)=0")
        return issues
    end

    allowed = Set(uniquelabels(trd))
    longlabels = Set((longopen, longhold))
    shortlabels = Set((shortopen, shorthold))
    longopenlabels = Set((longopen,))
    shortopenlabels = Set((shortopen,))

    # Hold labels are intentionally excluded from :long/:short direction for extreme checks:
    # hold represents a declining/flat continuation phase, not a new directional entry,
    # so start/end extreme invariants do not apply to hold sub-segments.
    _direction(lbl::TradeLabel) = lbl in longopenlabels ? :long : (lbl in shortopenlabels ? :short : :close)

    for ix in eachindex(labels)
        if !(labels[ix] in allowed)
            push!(issues, "invalid label at ix=$(ix): label=$(labels[ix]) allowed=$(collect(allowed))")
        end
    end

    # Build contiguous directional ranges: long/short/allclose
    # Also split on relix changes within the same direction: two adjacent directional
    # sub-segments that share a label but have different relix values are independent
    # segments (different buy anchors) and must be validated separately.
    relix_arr = (!isnothing(trd.df) && size(trd.df, 1) == n) ? trd.df[!, :relix] : nothing
    segments = Tuple{Int, Int, Symbol}[] # trend start, trend end, trend direction
    segstart = firstindex(labels)
    segdir = _direction(labels[segstart])
    for ix in (firstindex(labels)+1):lastindex(labels)
        d = _direction(labels[ix])
        relix_changed = (!isnothing(relix_arr) && d != :close && relix_arr[ix] != relix_arr[ix - 1])
        if d != segdir || relix_changed
            push!(segments, (segstart, ix - 1, segdir))
            segstart = ix
            segdir = d
        end
    end
    push!(segments, (segstart, lastindex(labels), segdir))

    # Hold segments must be preceded by a buy segment of the same direction.
    # This checks contiguous label segments, not coarse directional ranges.
    labelsegments = Tuple{Int, Int, TradeLabel}[]
    lstart = firstindex(labels)
    llbl = labels[lstart]
    for ix in (firstindex(labels)+1):lastindex(labels)
        if labels[ix] != llbl
            push!(labelsegments, (lstart, ix - 1, llbl))
            lstart = ix
            llbl = labels[ix]
        end
    end
    push!(labelsegments, (lstart, lastindex(labels), llbl))

    for segix in eachindex(labelsegments)
        lss, lse, lbl = labelsegments[segix]
        if lbl == longhold
            anchored_longopen = !isnothing(relix_arr) && (firstindex(labels) <= relix_arr[lss] <= lastindex(labels)) && (labels[relix_arr[lss]] == longopen)
            if !anchored_longopen && ((segix == firstindex(labelsegments)) || (labelsegments[segix - 1][3] != longopen))
                push!(issues, "long hold segment at $(lss):$(lse) must be preceded by a longopen segment")
            end
        elseif lbl == shorthold
            anchored_shortopen = !isnothing(relix_arr) && (firstindex(labels) <= relix_arr[lss] <= lastindex(labels)) && (labels[relix_arr[lss]] == shortopen)
            if !anchored_shortopen && ((segix == firstindex(labelsegments)) || (labelsegments[segix - 1][3] != shortopen))
                push!(issues, "short hold segment at $(lss):$(lse) must be preceded by a shortopen segment")
            end
        end
    end

    # Segment-level threshold and span checks using extrema-consistent
    # relative gain/loss within each segment (not only start/end).
    six = firstindex(segments)
    ss, se, dir = segments[six]
    for (lss, lse, lbl) in labelsegments
        if lbl == allclose
            continue
        end
        while (se < lse) && (six < lastindex(segments))
            six += 1
            ss, se, dir = segments[six]
        end
        
        validation_endix = lse
        if (lbl in (longopen, shortopen)) && (lse < lastindex(labels))
            side = lbl == longopen ? :long : :short
            if _is_further_extreme(pivots[lse + 1], pivots[lse], side; strict=true)
                validation_endix = lse + 1
            end
        end

        prev_same_side_hold = (lss > firstindex(labels)) && ((lbl == longopen && labels[lss - 1] == longhold) || (lbl == shortopen && labels[lss - 1] == shorthold))
        validation_startix = prev_same_side_hold ? (lss - 1) : lss

        withinsegmentoffset = ss < lss ? 1 : 0 # use last sample of previous labelsegment if this is in the same segment
        reldiff = _reldiff(pivots, lss-withinsegmentoffset, validation_endix)
        span = validation_endix - validation_startix + 1

        if lbl == longopen
            # For the first sub-segment of a coarse buy segment, use the actual entry anchor
            # (relix[lss] = the valley/bestlongix) for both span and threshold checks.
            # If the segment starts immediately after a `longhold` bar, reconstruct the same
            # effective entry anchor that the state machine uses for a promoted longopen.
            if ss == lss && !isnothing(relix_arr)
                buy_anchor = _crosscheck_buy_anchor(labels, relix_arr, lss, prev_same_side_hold)
                anchor_span = validation_endix - buy_anchor + 1
                anchor_reldiff = _reldiff(pivots, buy_anchor, validation_endix)
                if anchor_span < trd.minwindow
                    push!(issues, "longopen segment $(lss):$(lse) violates minwindow: span=$(anchor_span) < minwindow=$(trd.minwindow)")
                end
                if anchor_reldiff < trd.thres.longopen
                    push!(issues, "longopen segment $(lss):$(lse) violates threshold: reldiff=$(anchor_reldiff) < longopen=$(trd.thres.longopen)")
                end
            else
                if (ss == lss) && (span < trd.minwindow)
                    push!(issues, "longopen segment $(lss):$(lse) violates minwindow: span=$(span) < minwindow=$(trd.minwindow)")
                end
                if reldiff < trd.thres.longopen
                    push!(issues, "longopen segment $(lss):$(lse) violates threshold: reldiff=$(reldiff) < longopen=$(trd.thres.longopen)")
                end
            end
        elseif lbl == shortopen
            # Symmetric to longopen: use actual entry anchor for first sub-segment checks.
            # If the segment starts immediately after a `shorthold` bar, reconstruct the same
            # effective entry anchor that the state machine uses for a promoted shortopen.
            if ss == lss && !isnothing(relix_arr)
                buy_anchor = _crosscheck_buy_anchor(labels, relix_arr, lss, prev_same_side_hold)
                anchor_span = validation_endix - buy_anchor + 1
                anchor_reldiff = _reldiff(pivots, buy_anchor, validation_endix)
                if anchor_span < trd.minwindow
                    push!(issues, "shortopen segment $(lss):$(lse) violates minwindow: span=$(anchor_span) < minwindow=$(trd.minwindow)")
                end
                if anchor_reldiff > trd.thres.shortopen
                    push!(issues, "shortopen segment $(lss):$(lse) violates threshold: reldiff=$(anchor_reldiff) > shortopen=$(trd.thres.shortopen)")
                end
            else
                if (ss == lss) && (span < trd.minwindow)
                    push!(issues, "shortopen segment $(lss):$(lse) violates minwindow: span=$(span) < minwindow=$(trd.minwindow)")
                end
                if reldiff > trd.thres.shortopen
                    push!(issues, "shortopen segment $(lss):$(lse) violates threshold: reldiff=$(reldiff) > shortopen=$(trd.thres.shortopen)")
                end
            end
        elseif lbl == longhold
            invalidix = nothing
            for ix in lss:lse
                anchorix = !isnothing(relix_arr) ? _hold_anchorix(labels, relix_arr, ix, trd, longopen) : lss - 1
                if !_hold_continuation_allowed(pivots, anchorix, ix, trd, :long)
                    invalidix = ix
                    break
                end
            end
            if !isnothing(invalidix) && _crosscheck_reproduces_locally(trd, invalidix, longhold)
                push!(issues, "longhold segment $(lss):$(lse) sample $(invalidix) violates holdbehaviormode=$(trd.holdbehaviormode)")
            end
        elseif lbl == shorthold
            invalidix = nothing
            for ix in lss:lse
                anchorix = !isnothing(relix_arr) ? _hold_anchorix(labels, relix_arr, ix, trd, shortopen) : lss - 1
                if !_hold_continuation_allowed(pivots, anchorix, ix, trd, :short)
                    invalidix = ix
                    break
                end
            end
            if !isnothing(invalidix) && _crosscheck_reproduces_locally(trd, invalidix, shorthold)
                push!(issues, "shorthold segment $(lss):$(lse) sample $(invalidix) violates holdbehaviormode=$(trd.holdbehaviormode)")
            end
        end
    end

    # Range start/end should still align with local directional extremes, but hold-assisted
    # buy ranges are not required to set a new record high/low every `maxwindow` samples.
    for (ss, se, dir) in segments
        if dir == :long
            segminix = ss + argmin(view(pivots, ss:se)) - 1
            segmaxix = ss + argmax(view(pivots, ss:se)) - 1
            if segminix != ss
                if _max_consecutive_run(pivots, ss+1, se, pivots[ss], <) >= trd.minwindow
                    push!(issues, "long range $(ss):$(se) must start at a segment low extreme: start value=$(pivots[ss]), segment min=$(pivots[segminix]) at ix=$(segminix), minwindow=$(trd.minwindow)")
                end
            end
            if segmaxix != se
                if _max_consecutive_run(pivots, ss, se-1, pivots[se], >) >= trd.minwindow
                    push!(issues, "long range $(ss):$(se) must end at a segment high extreme: segment max at ix=$(segmaxix), range end=$(se), minwindow=$(trd.minwindow)")
                end
            end
        elseif dir == :short
            segmaxix = ss + argmax(view(pivots, ss:se)) - 1
            segminix = ss + argmin(view(pivots, ss:se)) - 1
            if segmaxix != ss
                if _max_consecutive_run(pivots, ss+1, se, pivots[ss], >) >= trd.minwindow
                    push!(issues, "short range $(ss):$(se) must start at a segment high extreme: start value=$(pivots[ss]), segment max=$(pivots[segmaxix]) at ix=$(segmaxix), minwindow=$(trd.minwindow)")
                end
            end
            if segminix != se
                if _max_consecutive_run(pivots, ss, se-1, pivots[se], <) >= trd.minwindow
                    push!(issues, "short range $(ss):$(se) must end at a segment low extreme: segment min at ix=$(segminix), range end=$(se), minwindow=$(trd.minwindow)")
                end
            end
        end
    end

    return issues
end

"""
Convenience overload that crosschecks labels from `trd.df` against pivot prices
from `trd.ohlcv`.

Returns `Vector{String}` where an empty vector means valid.
"""
function crosscheck(trd::Trend04)::Vector{String}
    issues = String[]
    if isnothing(trd.ohlcv)
        push!(issues, "missing ohlcv in Trend04: setbase! must be called before crosscheck(trd)")
    end
    if isnothing(trd.df)
        push!(issues, "missing df in Trend04: setbase! or supplement! must populate labels before crosscheck(trd)")
    end
    if !isempty(issues)
        return issues
    end

    pivots = Ohlcv.dataframe(trd.ohlcv)[!, :pivot]
    labels = trd.df[!, :label]
    return crosscheck(trd, labels, pivots)
end
#endregion Trend04

#region Trend05
"""
Trend05 implements a stronger emphasis on trend reversals compared to Trend04.
It provides target labels of type `TradeLabel` for a series of OHLCV data samples by applying the supplement! function as follows:

- longopen is only issued if 
    - the lead regression gradient is positive and
    - the relative distance of the current pivot price to the head of the current trend regression line is lower than -triggerdist or the support regression gradient is positive and
    - all samples from the current sample until (1 + targetgain) * current pivot price is reached, are longopen or longhold samples
- shortopen is only issued if 
    - the lead regression gradient is negative and
    - the relative distance of the current pivot price to the head of the current trend regression line is higher than +triggerdist or the support regression gradient is negative and
    - all samples from the current sample until (1 - targetgain) * current pivot price is reached, are shortopen or shorthold samples
- longhold is only issued if 
    - it follows a longopen or a longhold sample
    - the support regression gradient is positive
- shorthold is only issued if 
    - it follows a shortopen or a shorthold sample
    - the support regression gradient is negative
- allclose is issued if the above label conditions for longopen, longhold, shortopen, or shorthold is not applicable

Before targets can be generated a Features.Features006 object must be provided and populated with the required features, namely the regression features as required for trend05. 
This can be done via Trend05 creation or via setbase!(trd, f6).

The signed trend distance is `(pivot - trend.regry) / pivot`, matching the Features006
`ry` feature at offset zero. Negative values mean below the regression endpoint;
positive values mean above it. Thresholds include equality. Entry candidates still
require a positive trend regression endpoint, even though the denominator is the
positive observed pivot.

`targetminutes` (default 480) limits the elapsed time from an entry candidate to
reaching `targetgain`. Equality at the deadline is accepted. An expired candidate
does not emit an entry or its holds. `lastfinalix` is the last label row whose
entry decisions reached their target, broke their hold, or expired within the base.
"""
mutable struct Trend05 <: AbstractTargets
    leadregr::Int
    supportregr::Int
    trendregr::Int
    triggerdist::Float32
    targetgain::Float32
    targetminutes::Int
    ohlcv::Union{OhlcvData, Nothing}
    f6::Union{Features.Features006, Nothing}
    df::Union{DataFrame, Nothing}
    lastfinalix::Int

    function Trend05(; leadregr::Int=5, supportregr::Int=15, trendregr::Int=4*60,
        triggerdist::Float32=0.01f0, targetgain::Float32=0.01f0,
        targetminutes::Int=480, f6::Union{Nothing, Features.Features006}=nothing)
        trd = new(leadregr, supportregr, trendregr, triggerdist, targetgain, targetminutes, nothing, f6, nothing, 0)
        _trend05_validateconfig(trd)
        isnothing(f6) || _trend05_requiredfeatures(f6, trd)
        return trd
    end
end

"Assert that Trend05 regression windows, target horizon and gain thresholds are valid."
function _trend05_validateconfig(trd::Trend05)
    @assert trd.leadregr > 0 "leadregr=$(trd.leadregr) must be positive"
    @assert trd.supportregr > 0 "supportregr=$(trd.supportregr) must be positive"
    @assert trd.trendregr > 0 "trendregr=$(trd.trendregr) must be positive"
    @assert trd.triggerdist >= 0f0 "triggerdist=$(trd.triggerdist) must be nonnegative"
    @assert trd.targetgain > 0f0 "targetgain=$(trd.targetgain) must be positive"
    @assert trd.targetminutes > 0 "targetminutes=$(trd.targetminutes) must be positive"
    return nothing
end

function _trend05_requiredfeatures(f6::Features.Features006, trd::Trend05)
    required = NamedTuple[]
    for window in unique((trd.leadregr, trd.supportregr, trd.trendregr))
        push!(required, Features._grad(f6, window=window, offset=0))
        push!(required, Features._regry(f6, window=window, offset=0))
    end
    available = Features.f6all(f6)
    # Features006 stores all offsets of a regression feature in one no-offset fdfno column.
    # Therefore, an offset request configures the no-offset backing column used by Trend05.
    configured = requiredfeature -> any(availablefeature ->
        (availablefeature.f == requiredfeature.f) && (availablefeature.w == requiredfeature.w),
        available)
    @assert all(configured, required) "Trend05 requires regression features with matching kind and window=$(required), available=$(available)"
    return required
end

function setbase!(trd::Trend05, ohlcv::Ohlcv.OhlcvData)
    throw(ArgumentError("Trend05 requires setbase!(trd, f6::Features006); provide a prepared Features006 superset"))
end

function setbase!(trd::Trend05, f6::Features.Features006)
    _trend05_requiredfeatures(f6, trd)
    @assert !isnothing(Features.ohlcv(f6)) "Trend05 requires Features006 to have an OHLCV base before setbase!(trd, f6)"
    @assert !isnothing(f6.fdfno) "Trend05 requires Features006 to be supplemented before setbase!(trd, f6)"
    trd.f6 = f6
    trd.ohlcv = Features.ohlcv(f6)
    trd.df = nothing
    trd.lastfinalix = 0
    supplement!(trd)
    return nothing
end

function removebase!(trd::Trend05)
    trd.ohlcv = nothing
    trd.f6 = nothing
    trd.df = nothing
    trd.lastfinalix = 0
    return nothing
end

"""
Return the lead, support, and trend regression values from cached column vectors at row `ix`.

`supplement!` verifies that `fdfno` and the OHLCV dataframe have identical first
and last timestamps before the scan begins, so `ix` is aligned in both.
"""
function _trend05_regression(regressionvectors::NamedTuple, featureix::Integer)
    firstfeatureix = firstindex(regressionvectors.lead.grad)
    lastfeatureix = lastindex(regressionvectors.lead.grad)
    @assert firstfeatureix <= featureix <= lastfeatureix "regression index=$(featureix) must be within fdfno rows $(firstfeatureix):$(lastfeatureix)"
    return (
        lead=(regry=regressionvectors.lead.regry[featureix], grad=regressionvectors.lead.grad[featureix]),
        support=(regry=regressionvectors.support.regry[featureix], grad=regressionvectors.support.grad[featureix]),
        trend=(regry=regressionvectors.trend.regry[featureix], grad=regressionvectors.trend.grad[featureix]),
    )
end

"""Return the cached no-offset `fdfno` column names used by `Trend05`."""
function _trend05_regressioncolumns(trd::Trend05)::NamedTuple
    @assert !isnothing(trd.f6) "Trend05 requires Features006 before cached-column lookup"
    @assert !isnothing(trd.f6.fdfno) "Trend05 requires supplemented Features006 before cached-column lookup"

    regressioncolumns(window::Int) = (
        regry=Features.fdfnocol(trd.f6, Features._regry(trd.f6, window=window, offset=0)),
        grad=Features.fdfnocol(trd.f6, Features._grad(trd.f6, window=window, offset=0)),
    )
    columns = (
        lead=regressioncolumns(trd.leadregr),
        support=regressioncolumns(trd.supportregr),
        trend=regressioncolumns(trd.trendregr),
    )
    requiredcolumns = [columns.lead.regry, columns.lead.grad, columns.support.regry, columns.support.grad, columns.trend.regry, columns.trend.grad]
    @assert all(column -> column in names(trd.f6.fdfno), requiredcolumns) "Trend05 requires fdfno regression columns=$(requiredcolumns), available=$(names(trd.f6.fdfno))"
    return columns
end

"""Resolve the cached `Trend05` regression columns to typed vectors for repeated row access."""
function _trend05_regressionvectors(trd::Trend05, regressioncolumns::NamedTuple)::NamedTuple
    @assert !isnothing(trd.f6) "Trend05 requires Features006 before cached-column lookup"
    @assert !isnothing(trd.f6.fdfno) "Trend05 requires supplemented Features006 before cached-column lookup"
    fdfno = trd.f6.fdfno
    return (
        lead=(regry=fdfno[!, regressioncolumns.lead.regry], grad=fdfno[!, regressioncolumns.lead.grad]),
        support=(regry=fdfno[!, regressioncolumns.support.regry], grad=fdfno[!, regressioncolumns.support.grad]),
        trend=(regry=fdfno[!, regressioncolumns.trend.regry], grad=fdfno[!, regressioncolumns.trend.grad]),
    )
end

function _trend05_entry(trd::Trend05, pivot::Float32, lead, support, trend, side::Symbol)::Bool
    if isnothing(lead) || isnothing(support) || isnothing(trend)
        return false
    end
    trend.regry > 0f0 || return false
    @assert isfinite(pivot) && pivot > 0f0 "Trend05 requires a positive finite pivot=$(pivot)"
    distance = (pivot - trend.regry) / pivot
    if side === :long
        return lead.grad > 0f0 && ((distance <= -trd.triggerdist) || (support.grad > 0f0))
    end
    return lead.grad < 0f0 && ((distance >= trd.triggerdist) || (support.grad < 0f0))
end

@inline function _trend05_hold(support, side::Symbol)::Bool
    return !isnothing(support) && (side === :long ? support.grad > 0f0 : support.grad < 0f0)
end

"Check a numeric support gradient against the required hold direction."
@inline function _trend05_hold(supportgrad::Real, side::Symbol)::Bool
    return side === :long ? supportgrad > 0f0 : supportgrad < 0f0
end

"""
Return `(targetix, resolved)` of a `side` entry at `ix`. `targetix` is the first row that reaches the target gain
with uninterrupted holds since `ix` and no later than `targetminutes` elapsed minutes,
otherwise `nothing`. `resolved` is false only when the available history ends before
the deadline without reaching the target or breaking a hold. Regression columns and
timestamps are passed as vectors so the forward scan avoids repeated DataFrame lookups.
"""
function _trend05_candidate(trd::Trend05, pivots, ix::Integer, side::Symbol,
        regressionvectors::NamedTuple, timestamps::AbstractVector{DateTime}, featureoffset::Integer)
    featureix = ix + featureoffset
    regressions = _trend05_regression(regressionvectors, featureix)
    _trend05_entry(trd, pivots[ix], regressions.lead, regressions.support, regressions.trend, side) || return (nothing, true)
    target = pivots[ix] * (side === :long ? 1f0 + trd.targetgain : 1f0 - trd.targetgain)
    deadline = timestamps[featureix] + Minute(trd.targetminutes)
    for holdix in (ix + 1):lastindex(pivots)
        featureix = holdix + featureoffset
        timestamps[featureix] > deadline && return (nothing, true)
        _trend05_hold(regressionvectors.support.grad[featureix], side) || return (nothing, true)
        (side === :long ? pivots[holdix] >= target : pivots[holdix] <= target) && return (holdix, true)
    end
    return (nothing, timestamps[lastindex(pivots) + featureoffset] >= deadline)
end

"""
    supplement!(trd::Trend05)

Update targets after supplementing the underlying Features006. For appended OHLCV
rows, preserve the final prefix and rescan from the first unresolved entry decision.
This decision can precede the last emitted open signal. Without appended rows or
with a different timestamp prefix, recalculate all targets.
Assert that Features006 is supplemented for its current OHLCV base before checking alignment.
"""
function supplement!(trd::Trend05)
    isnothing(trd.ohlcv) && return nothing
    _trend05_validateconfig(trd)
    @assert !isnothing(trd.f6) "Trend05 requires a prepared Features006 superset"
    _trend05_requiredfeatures(trd.f6, trd)
    odf = Ohlcv.dataframe(trd.ohlcv)
    @assert !isnothing(trd.f6.fdfno) "Trend05 requires supplemented Features006 before supplement!(trd)"
    @assert Features.issupplementedcurrent(trd.f6) "Trend05 requires Features.supplement!(f6) to run after the latest OHLCV change and before supplement!(trd); OHLCV rows=$(size(odf, 1)), F6 no-offset rows=$(size(trd.f6.fdfno, 1))"
    if size(odf, 1) > 0
        featurefirstix = findfirst(==(odf[begin, :opentime]), trd.f6.fdfno[!, :opentime])
        @assert !isnothing(featurefirstix) "Trend05 requires the first OHLCV timestamp $(odf[begin, :opentime]) to exist in Features006"
        featurelastix = featurefirstix + size(odf, 1) - 1
        @assert featurefirstix <= lastindex(trd.f6.fdfno, 1) "Trend05 requires the first OHLCV timestamp $(odf[begin, :opentime]) in Features006 timestamps $(first(trd.f6.fdfno[!, :opentime])):$(last(trd.f6.fdfno[!, :opentime]))"
        @assert featurelastix <= lastindex(trd.f6.fdfno, 1) "Trend05 requires Features006 timestamps to cover OHLCV through $(odf[end, :opentime]); mapped fdfno end index=$(featurelastix), available rows=$(size(trd.f6.fdfno, 1))"
        @assert trd.f6.fdfno[featurefirstix:featurelastix, :opentime] == odf[!, :opentime] "Trend05 requires matching OHLCV and Features006 timestamps over the target range"
    else
        featurefirstix = 1
    end
    regressioncolumns = _trend05_regressioncolumns(trd)
    regressionvectors = _trend05_regressionvectors(trd, regressioncolumns)
    timestamps = trd.f6.fdfno[!, :opentime]
    pivots = Float32.(odf[!, :pivot])
    featureoffset = featurefirstix - firstindex(odf, 1)
    previousrows = isnothing(trd.df) ? 0 : nrow(trd.df)
    appended = 0 < previousrows < length(pivots) && trd.df[!, :opentime] == odf[1:previousrows, :opentime]
    restartix = appended ? trd.lastfinalix + 1 : firstindex(pivots)
    if appended
        append!(trd.df, DataFrame(opentime=odf[(previousrows + 1):end, :opentime],
            label=fill(allclose, length(pivots) - previousrows), relgain=zeros(Float32, length(pivots) - previousrows)))
        trd.df[restartix:end, :label] .= allclose
        trd.df[restartix:end, :relgain] .= 0f0
    else
        trd.df = DataFrame(opentime=copy(odf[!, :opentime]), label=fill(allclose, length(pivots)), relgain=zeros(Float32, length(pivots)))
    end
    labels = trd.df[!, :label]
    relgains = trd.df[!, :relgain]
    firstunresolvedix = nothing
    ix = restartix
    while ix <= lastindex(pivots)
        longtarget, longresolved = _trend05_candidate(trd, pivots, ix, :long, regressionvectors, timestamps, featureoffset)
        shorttarget, shortresolved = isnothing(longtarget) ? _trend05_candidate(trd, pivots, ix, :short, regressionvectors, timestamps, featureoffset) : (nothing, true)
        isnothing(firstunresolvedix) && !(longresolved && shortresolved) && (firstunresolvedix = ix)
        if !isnothing(longtarget)
            labels[ix] = longopen
            relgains[ix] = (pivots[longtarget] - pivots[ix]) / pivots[ix]
            for holdix in (ix + 1):longtarget
                labels[holdix] = longhold
                relgains[holdix] = (pivots[longtarget] - pivots[holdix]) / pivots[holdix]
            end
            ix = longtarget + 1
        elseif !isnothing(shorttarget)
            labels[ix] = shortopen
            relgains[ix] = (pivots[shorttarget] - pivots[ix]) / pivots[ix]
            for holdix in (ix + 1):shorttarget
                labels[holdix] = shorthold
                relgains[holdix] = (pivots[shorttarget] - pivots[holdix]) / pivots[holdix]
            end
            ix = shorttarget + 1
        else
            ix += 1
        end
    end
    trd.lastfinalix = isnothing(firstunresolvedix) ? lastindex(pivots) : firstunresolvedix - 1
    return nothing
end

include("trend07.jl")
include("trend07calibration.jl")

uniquelabels(::Trend05) = [longopen, longhold, shortopen, shorthold, allclose]
firstrowix(trd::Union{Trend05, Trend07})::Int = isnothing(trd.df) ? 1 : (nrow(trd.df) > 0 ? firstindex(trd.df[!, :label]) : 1)
lastrowix(trd::Union{Trend05, Trend07})::Int = isnothing(trd.df) ? 0 : (nrow(trd.df) > 0 ? lastindex(trd.df[!, :label]) : 0)

function df(trd::Union{Trend05, Trend07}, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractDataFrame
    return isnothing(trd.df) ? DataFrame(opentime=DateTime[], label=TradeLabel[], relgain=Float32[]) : view(trd.df, firstix:lastix, :)
end

df(trd::Union{Trend05, Trend07}, startdt::DateTime, enddt::DateTime) = df(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
labels(trd::Union{Trend05, Trend07}, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = isnothing(trd.df) ? TradeLabel[] : view(trd.df, firstix:lastix, :label)
labels(trd::Union{Trend05, Trend07}, startdt::DateTime, enddt::DateTime) = labels(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
relativegain(trd::Union{Trend05, Trend07}, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = isnothing(trd.df) ? Float32[] : view(trd.df, firstix:lastix, :relgain)
relativegain(trd::Union{Trend05, Trend07}, startdt::DateTime, enddt::DateTime) = relativegain(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
labelbinarytargets(trd::Union{Trend05, Trend07}, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labels(trd, firstix, lastix) .== label
labelbinarytargets(trd::Union{Trend05, Trend07}, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelbinarytargets(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
labelrelativegain(trd::Union{Trend05, Trend07}, label::TradeLabel, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd)) = labelbinarytargets(trd, label, firstix, lastix) .* relativegain(trd, firstix, lastix)
labelrelativegain(trd::Union{Trend05, Trend07}, label::TradeLabel, startdt::DateTime, enddt::DateTime) = labelrelativegain(trd, label, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))
labelvalues(trd::Union{Trend05, Trend07}, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractDataFrame = df(trd, firstix, lastix)
labelvalues(trd::Union{Trend05, Trend07}, startdt::DateTime, enddt::DateTime)::AbstractDataFrame = df(trd, startdt, enddt)

"Return a description of Trend05 including its base, regressions, gain and target deadline."
function describe(trd::Trend05)
    base = isnothing(trd.ohlcv) ? "Base?" : trd.ohlcv.base
    return "$(typeof(trd))_$(base)_leadregr=$(trd.leadregr)_supportregr=$(trd.supportregr)_trendregr=$(trd.trendregr)_triggerdist=$(trd.triggerdist)_targetgain=$(trd.targetgain)_targetminutes=$(trd.targetminutes)"
end

#endregion Trend05
#region TradePairs

@inline _islongtradepairlabel(label::TradeLabel) = (label == longopen) || (label == longhold)
@inline _isshorttradepairlabel(label::TradeLabel) = (label == shortopen) || (label == shorthold)

"""
Trend-phase targets derived from `Trend04` labels.

`TradePairs` now exposes the smoother phase representation used by the LSTM:
- `up` while a long trend is active
- `down` while a short trend is active
- `flat` outside directional trends

The previous `entryfraction` / `exitfraction` split is intentionally ignored.
Trade actions are derived later from phase transitions: entering `up`/`down`
opens a trade and returning to `flat` closes it.
"""
mutable struct TradePairs <: AbstractTargets
    trendtarget::Trend04
    ohlcv::Union{OhlcvData, Nothing}
    df::Union{DataFrame, Nothing}
    function TradePairs(trendtarget::Trend04; entryfraction::AbstractFloat=0.1f0, exitfraction::AbstractFloat=0.1f0)
        return new(trendtarget, nothing, nothing)
    end
end

TradePairs(minwindow::Int, maxwindow::Int, thres::LabelThresholds; entryfraction::AbstractFloat=0.1f0, exitfraction::AbstractFloat=0.1f0) = TradePairs(Trend04(minwindow, maxwindow, thres); entryfraction=entryfraction, exitfraction=exitfraction)

"Return the ordered phase labels used by `TradePairs`."
uniquelabels(tp::TradePairs) = [up, down, flat]

function _apply_tradepair_segment!(outlabels::AbstractVector{TrendPhase}, pivots::AbstractVector{<:AbstractFloat}, startix::Int, endix::Int, trend::TrendPhase)
    @assert (trend == up) || (trend == down) "trend=$(trend) must be up or down"
    @assert firstindex(outlabels) <= startix <= endix <= lastindex(outlabels) "invalid segment bounds: startix=$(startix) endix=$(endix) lastindex(outlabels)=$(lastindex(outlabels))"
    outlabels[startix:endix] .= trend
    return outlabels
end

"""
    tradepairlabels(tp::TradePairs, labels, pivots; groups=nothing)

Convert dense `Trend04` labels into the coarse phase labels `up`, `down`, and
`flat`. `groups` can be used to prevent trend segments from crossing independent
ranges.
"""
function tradepairlabels(tp::TradePairs, labels::AbstractVector, pivots::AbstractVector{<:AbstractFloat}; groups=nothing)::Vector{TrendPhase}
    n = length(labels)
    @assert length(pivots) == n "length(pivots)=$(length(pivots)) must equal length(labels)=$(n)"

    tlabels = TradeLabel[lbl isa TradeLabel ? lbl : tradelabel(string(lbl)) for lbl in labels]
    groupvec = isnothing(groups) ? fill(1, n) : collect(groups)
    @assert length(groupvec) == n "length(groups)=$(length(groupvec)) must equal length(labels)=$(n)"

    outlabels = fill(flat, n)
    i = firstindex(tlabels)
    while i <= lastindex(tlabels)
        label = tlabels[i]
        if _islongtradepairlabel(label) || _isshorttradepairlabel(label)
            trend = _islongtradepairlabel(label) ? up : down
            groupid = groupvec[i]
            j = i
            while (j <= lastindex(tlabels)) && (groupvec[j] == groupid) && ((trend == up && _islongtradepairlabel(tlabels[j])) || (trend == down && _isshorttradepairlabel(tlabels[j])))
                j += 1
            end
            endix = j - 1
            _apply_tradepair_segment!(outlabels, pivots, i, endix, trend)
            i = endix + 1
        else
            outlabels[i] = flat
            i += 1
        end
    end
    return outlabels
end

"Convert a row-aligned dataframe with trend labels and pivots into trade-pair labels."
function tradepairlabels(tp::TradePairs, df::AbstractDataFrame; labelcol::Symbol=:target, pivotcol::Symbol=:pivot, groupcols::Vector{Symbol}=[:coin, :rangeid])::Vector{TradeLabel}
    @assert labelcol in propertynames(df) "missing labelcol=$(labelcol); names(df)=$(names(df))"
    @assert pivotcol in propertynames(df) "missing pivotcol=$(pivotcol); names(df)=$(names(df))"
    @assert all(col -> col in propertynames(df), groupcols) "missing groupcols=$(groupcols); names(df)=$(names(df))"

    groups = isempty(groupcols) ? nothing : [Tuple(df[rowix, col] for col in groupcols) for rowix in axes(df, 1)]
    return tradepairlabels(tp, df[!, labelcol], Float32.(df[!, pivotcol]); groups=groups)
end

function setbase!(tp::TradePairs, ohlcv::Ohlcv.OhlcvData)
    tp.ohlcv = ohlcv
    setbase!(tp.trendtarget, ohlcv)
    tp.df = DataFrame()
    supplement!(tp)
end

function removebase!(tp::TradePairs)
    tp.ohlcv = nothing
    tp.df = nothing
    removebase!(tp.trendtarget)
end

function supplement!(tp::TradePairs)
    if isnothing(tp.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in TradePairs - nothing to supplement")
        return
    end
    supplement!(tp.trendtarget)
    if isnothing(tp.trendtarget.df)
        tp.df = DataFrame()
        return
    end
    basedf = tp.trendtarget.df
    pivots = Ohlcv.dataframe(tp.ohlcv)[!, :pivot]
    pairlabels = tradepairlabels(tp, basedf[!, :label], pivots)
    tp.df = DataFrame(
        opentime=basedf[!, :opentime],
        relix=basedf[!, :relix],
        trendlabel=basedf[!, :label],
        label=pairlabels,
    )
end

function timerangecut!(tp::TradePairs)
    if isnothing(tp.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in TradePairs - no time range to cut")
        return
    end
    timerangecut!(tp.trendtarget)
    tp.ohlcv = tp.trendtarget.ohlcv
    supplement!(tp)
end

describe(tp::TradePairs) = "$(typeof(tp))_phase-targets_$(describe(tp.trendtarget))"
firstrowix(tp::TradePairs)::Int = isnothing(tp.df) ? 1 : (size(tp.df, 1) > 0 ? firstindex(tp.df[!, 1]) : 1)
lastrowix(tp::TradePairs)::Int = isnothing(tp.df) ? 0 : (size(tp.df, 1) > 0 ? lastindex(tp.df[!, 1]) : 0)

function df(tp::TradePairs, firstix::Integer=firstrowix(tp), lastix::Integer=lastrowix(tp))::AbstractDataFrame
    return isnothing(tp.df) ? DataFrame(opentime=DateTime[], relix=Int[], trendlabel=TradeLabel[], label=TrendPhase[]) : view(tp.df, firstix:lastix, :)
end

df(tp::TradePairs, startdt::DateTime, enddt::DateTime) = df(tp, Ohlcv.rowix(tp.df[!, :opentime], startdt), Ohlcv.rowix(tp.df[!, :opentime], enddt))
labelbinarytargets(tp::TradePairs, label, firstix::Integer=firstrowix(tp), lastix::Integer=lastrowix(tp)) = labels(tp, firstix, lastix) .== label
labelbinarytargets(tp::TradePairs, label, startdt::DateTime, enddt::DateTime) = labelbinarytargets(tp, label, Ohlcv.rowix(tp.df[!, :opentime], startdt), Ohlcv.rowix(tp.df[!, :opentime], enddt))
labelrelativegain(tp::TradePairs, label, firstix::Integer=firstrowix(tp), lastix::Integer=lastrowix(tp)) = labelbinarytargets(tp, label, firstix, lastix) .* relativegain(tp, firstix, lastix)
labelrelativegain(tp::TradePairs, label, startdt::DateTime, enddt::DateTime) = labelrelativegain(tp, label, Ohlcv.rowix(tp.df[!, :opentime], startdt), Ohlcv.rowix(tp.df[!, :opentime], enddt))
labels(tp::TradePairs, firstix::Integer=firstrowix(tp), lastix::Integer=lastrowix(tp))::AbstractVector = isnothing(tp.df) ? TrendPhase[] : view(tp.df, firstix:lastix, :label)
labels(tp::TradePairs, startdt::DateTime, enddt::DateTime) = labels(tp, Ohlcv.rowix(tp.df[!, :opentime], startdt), Ohlcv.rowix(tp.df[!, :opentime], enddt))
relativegain(tp::TradePairs, firstix::Integer=firstrowix(tp), lastix::Integer=lastrowix(tp))::AbstractVector = relativegain(tp.trendtarget, firstix, lastix)
relativegain(tp::TradePairs, startdt::DateTime, enddt::DateTime) = relativegain(tp.trendtarget, startdt, enddt)

function Base.show(io::IO, tp::TradePairs)
    basemsg = isnothing(tp.ohlcv) ? "no ohlcv base" : string(tp.ohlcv.base)
    rangemsg = if isnothing(tp.df) || (size(tp.df, 1) == 0)
        "no df"
    else
        "from $(tp.df[begin, :opentime]) to $(tp.df[end, :opentime])"
    end
    println(io, "TradePairs phase targets base=$(basemsg) $(rangemsg)")
    println(io, "TradePairs trendtarget=$(tp.trendtarget)")
end
#endregion TradePairs


#region Bounds01

"""
Provides an lowtarget and hightarget within the coming `window` samples that indicate the upper and lower price targets, which can be used as limits for trade orders.
For convenience, provides an hightarget and lowertarget estimation within the coming `window` samples based on center and width.
"""
mutable struct Bounds01 <: AbstractTargets
    window::Int # in minutes
    ohlcv::Union{OhlcvData, Nothing}
    df::Union{DataFrame, Nothing} # columns: opentime, lowtarget, hightarget
    function Bounds01(window)
        @assert 0 < window  "condition violated: 0 < window=$(window) "
        trd = new(window, nothing, nothing)
        return trd
    end
end

function setbase!(trd::Bounds01, ohlcv::Ohlcv.OhlcvData)
    @assert size(Ohlcv.dataframe(ohlcv), 1) > 0 "condition violated: ohlcv=$(ohlcv) has no data rows"
    trd.ohlcv = ohlcv
    trd.df = DataFrame()
    supplement!(trd)
end

function removebase!(trd::Bounds01)
    trd.ohlcv = nothing
    trd.df = nothing
end


function supplement!(trd::Bounds01)
    if isnothing(trd.ohlcv) 
        (verbosity >= 2) && println("no ohlcv found in trd - nothing to supplement")
        return
    end
    odf = Ohlcv.dataframe(trd.ohlcv)
    piv = odf[!, :pivot]
    if length(piv) > 0
        if size(trd.df, 1) > 0
            @assert trd.df[begin, :opentime] == odf[begin, :opentime] "$(trd.df[begin, :opentime]) != $(odf[begin, :opentime])"
            startix = firstindex(piv) + size(trd.df, 1)
        else
            startix = firstindex(piv)
        end
        
        odfview = view(odf, startix:lastindex(odf, 1), :)
        
        if size(odfview, 1) > 0
            dfnew = DataFrame()
            dfnew[!, :hightarget] = Features.rollingmax(odfview[!, :high], trd.window)
            dfnew[!, :lowtarget] = Features.rollingmin(odfview[!, :low], trd.window)
            dfnew[!, :opentime] = odfview[!, :opentime]
        end
        
        trd.df = vcat(trd.df, dfnew)
        @assert size(trd.df, 1) == length(piv) "size(trd.df, 1)=$(size(trd.df, 1)) should match length(piv)=$(length(piv))"
    end
end

uniquelabels(trd::Bounds01) = ["lowtarget", "hightarget"] 

function timerangecut!(trd::Bounds01)
    if isnothing(trd.ohlcv)
        (verbosity >= 2) && println("no ohlcv found in trd - no time range to cut")
        return
    end
    # cut at start requires maxix correction, cut at end requires recalculation of last maxwindow elements
    startdt = Ohlcv.dataframe(trd.ohlcv)[begin, :opentime]
    startix = Ohlcv.rowix(trd.df[!, :opentime], startdt)
    enddt = Ohlcv.dataframe(trd.ohlcv)[end, :opentime]
    endix = Ohlcv.rowix(trd.df[!, :opentime], enddt)
    trd.df = trd.df[startix:endix, :]
end

"""
Returns a DataFrame with the columns hightarget and lowtarget indicating the expected price range targets.
If `relpricediff` is true, the targets are relative price differences to the corresponding pivot price, otherwise absolute price targets.
"""
function lowhigh(trd::Bounds01, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd); relpricediff=true)::AbstractDataFrame 
    df1 = labelvalues(trd, firstix, lastix)
    if relpricediff
        df = DataFrame()
        piv = Ohlcv.dataframe(trd.ohlcv)[!, :pivot]
        df[!, :hightarget] = (df1[!, :hightarget] - piv[firstix:lastix]) ./ piv[firstix:lastix]
        df[!, :lowtarget] = (df1[!, :lowtarget] - piv[firstix:lastix]) ./ piv[firstix:lastix]
    else
        df = df1
    end
    return df
end

lowhigh(trd::Bounds01, startdt::DateTime, enddt::DateTime; relpricediff=true)::AbstractDataFrame = lowhigh(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt); relpricediff=relpricediff)

"""
Returns a DataFrame with the columns centertarget and widthtarget indicating the expected price range targets.
If `relpricediff` is true, the targets are relative price differences to the corresponding pivot price, otherwise absolute price targets.
"""
function centerwidth(trd::Bounds01, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd); relpricediff=true)::AbstractDataFrame
    df_abs = lowhigh(trd, firstix, lastix; relpricediff=false)
    if relpricediff
        piv = Ohlcv.dataframe(trd.ohlcv)[firstix:lastix, :pivot]
        return lowhigh2centerwidth(df_abs[!, :lowtarget], df_abs[!, :hightarget], piv)
    else
        return lowhigh2centerwidth(df_abs[!, :lowtarget], df_abs[!, :hightarget])
    end
end
centerwidth(trd::Bounds01, startdt::DateTime, enddt::DateTime; relpricediff=true)::AbstractDataFrame = centerwidth(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt); relpricediff=relpricediff)

labelvalues(trd::Bounds01, firstix::Integer=firstrowix(trd), lastix::Integer=lastrowix(trd))::AbstractDataFrame = view(trd.df, firstix:lastix, [:lowtarget, :hightarget])
labelvalues(trd::Bounds01, startdt::DateTime, enddt::DateTime)::AbstractDataFrame = labelvalues(trd, Ohlcv.rowix(trd.df[!, :opentime], startdt), Ohlcv.rowix(trd.df[!, :opentime], enddt))

describe(trd::Bounds01) = "$(typeof(trd))_$(isnothing(trd.ohlcv) ? "Base?" : trd.ohlcv.base)_window=$(trd.window)"
firstrowix(trd::Bounds01)::Int = isnothing(trd.df) ? 1 : (size(trd.df, 1) > 0 ? firstindex(trd.df[!, 1]) : 1)
lastrowix(trd::Bounds01)::Int = isnothing(trd.df) ? 0 : (size(trd.df, 1) > 0 ? lastindex(trd.df[!, 1]) : 0)

function Base.show(io::IO, trd::Bounds01)
    println(io, "Bounds01 targets base=$(isnothing(trd.ohlcv) ? "no ohlcv base" : trd.ohlcv.base), window=$(trd.window) $(isnothing(trd.df) ? "no df" : "from $(trd.df[begin, :opentime]) to $(trd.df[end, :opentime]) ")")
    println(io, "Bounds01 ohlcv=$(trd.ohlcv)")
end

"""
Returns a DataFrame with columns :lowtarget and :hightarget based on the absolute center and absolute width values of the input vectors.
If base is provided, the center and width values are interpreted as relative price differences to the corresponding base price, otherwise absolute price targets.
"""
function centerwidth2lowhigh(center::AbstractVector{<:Real}, width::AbstractVector{<:Real}, base::Union{Nothing, AbstractVector{<:Real}}=nothing)::DataFrame
    @assert length(center) == length(width) "condition violated: length(center)=$(length(center)) should match length(width)=$(length(width))"
    @assert all(width .>= 0) "condition violated: all(width .>= 0) should hold but found width[1:10]=$(width[begin:begin+10]), length(width)=$(length(width))"
    @assert all(center .>= 0) "condition violated: all(center .>= 0) should hold but found center[1:10]=$(center[begin:begin+10]), length(center)=$(length(center))"
    if !isnothing(base)
        @assert length(center) == length(base) "condition violated: length(center)=$(length(center)) should match length(base)=$(length(base))"
        center = base .* (1 .+ center)
        width = base .* width
    end
    lowtarget = clamp.(center .- width ./ 2, 0f0, Inf32)
    hightarget = clamp.(center .+ width ./ 2, 0f0, Inf32)
    if !isnothing(base)
        lowtarget = (lowtarget .- base) ./ base
        hightarget = (hightarget .- base) ./ base
    end
    return DataFrame(lowtarget=lowtarget, hightarget=hightarget)
end

"""
Returns a DataFrame with columns :centertarget and :widthtarget based on the absolute lowtarget and absolute hightarget values of the input vectors"
If `relpricediff` is true, the targets are relative price differences to the corresponding pivot price, otherwise absolute price targets.
"""
function lowhigh2centerwidth(lowtarget::AbstractVector{<:Real}, hightarget::AbstractVector{<:Real}, base::Union{Nothing, AbstractVector{<:Real}}=nothing)::DataFrame
    @assert length(lowtarget) == length(hightarget) "condition violated: length(lowtarget)=$(length(lowtarget)) should match length(hightarget)=$(length(hightarget))"
    @assert all(0 .<= lowtarget .<= hightarget) "condition violated: all(lowtarget .<= hightarget) should hold but found lowtarget=$(lowtarget) and hightarget=$(hightarget)"
    center = (lowtarget .+ hightarget) ./ 2
    width = clamp.(hightarget .- lowtarget, 0f0, Inf32)
    if !isnothing(base)
        @assert length(center) == length(base) "condition violated: length(center)=$(length(center)) should match length(base)=$(length(base))"
        center = (center .- base) ./ base
        width = width ./ base
    end
    return DataFrame(centertarget=center, widthtarget=width)
end

#endregion Bounds01

include("targetstore.jl")

end  # module
