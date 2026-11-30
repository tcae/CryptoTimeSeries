"""
Minimal TradingStrategy module retained for Trade integration and TrendDetector workflows.

This module intentionally keeps only the API surface required by:
- Trade/src/Trade.jl
- scripts/TrendDetector.jl
- scripts/tradereal.jl
- scripts/tradesim.jl
"""
module TradingStrategy

using DataFrames, Dates, CategoricalArrays, SHA
using EnvConfig, Features, Targets, Classify, Xch, Ohlcv, TSM

"""Return the normalized config-scoped subfolder used for persisted trade artifacts."""
function tradesfolder(stem::AbstractString="gains")::String
    normalized = replace(normpath(splitext(String(stem))[1]), '\\' => '/')
    return startswith(normalized, "trades/") || (normalized == "trades") ? normalized : joinpath("trades", normalized)
end

"""Return the aggregate storage key used for one persisted trade artifact."""
tradesaggregate(stem::AbstractString="gains") = joinpath("trades", splitext(basename(String(stem)))[1] * "_all")

"""Return the per-coin storage key used for one persisted trade artifact."""
tradefilename(coin::AbstractString; stem::AbstractString="gains") = joinpath(tradesfolder(stem), uppercase(strip(String(coin))))

function _tradebasekey(tradedf::AbstractDataFrame, ix::Integer)::Union{Nothing, String}
    if :pair in propertynames(tradedf)
        pair = tradedf[ix, :pair]
        if !ismissing(pair)
            bq = Xch.basequote(String(pair))
            return uppercase(String(bq.basecoin))
        end
    end
    return nothing
end

"""Persist a trades dataframe into config-scoped storage, plus optional aggregate copy."""
function savetrades(tradedf::AbstractDataFrame; stem::AbstractString="gains", include_aggregate::Bool=true)
    if size(tradedf, 1) == 0
        return String[]
    end
    @assert :pair in propertynames(tradedf) "tradedf must contain a :pair column; names=$(names(tradedf))"

    paths = String[]
    basekeys = [_tradebasekey(tradedf, ix) for ix in 1:nrow(tradedf)]
    @assert all(!isnothing, basekeys) "tradedf must provide a resolvable base via :pair for every row; names=$(names(tradedf))"
    coins = unique(String[key for key in basekeys if !isnothing(key)])
    for coin in coins
        selectrows = [!isnothing(key) && (key == coin) for key in basekeys]
        coindf = DataFrame(tradedf[selectrows, :])
        if size(coindf, 1) > 0
            push!(paths, EnvConfig.savedf(coindf, tradefilename(coin; stem=stem)))
        end
    end
    if include_aggregate
        push!(paths, EnvConfig.savedf(DataFrame(tradedf), tradesaggregate(stem)))
    end
    return paths
end

"""Load persisted trades, preferring aggregate cache over per-coin fragments."""
function loadtrades(; stem::AbstractString="gains")
    aggregate = EnvConfig.readdf(tradesaggregate(stem))
    if !isnothing(aggregate) && (size(aggregate, 1) > 0)
        return DataFrame(aggregate)
    end

    folderpath = normpath(joinpath(EnvConfig.logfolder(), tradesfolder(stem)))
    isdir(folderpath) || return DataFrame()

    parts = DataFrame[]
    for entry in readdir(folderpath; join=false, sort=true)
        name = splitext(entry)[1]
        piece = EnvConfig.readdf(name; folderpath=folderpath)
        if !isnothing(piece) && (size(piece, 1) > 0)
            push!(parts, DataFrame(piece))
        end
    end
    return isempty(parts) ? DataFrame() : reduce(vcat, parts; cols=:union)
end

"""Load persisted trades for one specific coin."""
function loadtrades(coin::AbstractString; stem::AbstractString="gains")
    tradedf = EnvConfig.readdf(tradefilename(coin; stem=stem))
    return isnothing(tradedf) ? DataFrame() : DataFrame(tradedf)
end

@inline islongopenlabel(label::TradeLabel) = (label == longopen) || (label == longstrongopen)
@inline isshortopenlabel(label::TradeLabel) = (label == shortopen) || (label == shortstrongopen)
@inline islongholdoropenlabel(label::TradeLabel) = (label == longhold) || islongopenlabel(label)
@inline isshortholdoropenlabel(label::TradeLabel) = (label == shorthold) || isshortopenlabel(label)
@inline islongcloselabel(label::TradeLabel) = (label == allclose) || (label == longstrongclose) || (label == longclose)
@inline isshortcloselabel(label::TradeLabel) = (label == shortclose) || (label == shortstrongclose) || (label == allclose)

"""
Lane state for open/close intent and realized-entry bookkeeping.

- `label`: directional open/close intent or `ignore`
- `closeprice`: active close limit (or 0f0 when absent)
- `openprice`: intended/realized entry anchor
- `openix`: realized entry bar index (0 means not realized)
"""
mutable struct TradeAction
    label::Union{TradeLabel, Nothing}
    closeprice::Float32
    openprice::Float32
    openix::Integer
    function TradeAction(label::Union{TradeLabel, Nothing}=ignore, closeprice=0f0, openprice=0f0, openix=0)
        ta = new(label, closeprice, openprice, openix)
        isopen(ta)
        return ta
    end
end

"""Return whether a trade action currently carries an active limit order."""
function isopen(ta::TradeAction)
    if ta.closeprice > 0f0
        @assert (ta.label != ignore) && (ta.closeprice > 0f0) && (ta.openprice > 0f0) "(ta.label != ignore) && (ta.closeprice > 0f0) && (ta.openprice > 0f0); got label=$(ta.label), closeprice=$(ta.closeprice), openprice=$(ta.openprice)"
    end
    return ta.closeprice > 0f0
end

"""Clear all order state from a trade action."""
function removeorder!(ta::TradeAction)
    ta.label = ignore
    ta.closeprice = 0f0
    ta.openprice = 0f0
    ta.openix = 0
    return ta
end

@inline _islongopenaction(label) = label in [longopen, longstrongopen]
@inline _isshortopenaction(label) = label in [shortopen, shortstrongopen]

"""Clear one lane state completely."""
function _clearactionlane!(ta::TradeAction)
    ta.label = ignore
    ta.closeprice = 0f0
    ta.openprice = 0f0
    ta.openix = 0
    return ta
end

"""Clear only open-intent labels while preserving close guidance."""
function _clearopenintent!(ta::TradeAction)
    if ta.label in [longopen, longstrongopen, shortopen, shortstrongopen]
        ta.label = ignore
    end
    return ta
end

@inline _lanehascloseguidance(ta::TradeAction) = (ta.openprice > 0f0) && (ta.closeprice > 0f0)
@inline _price_in_bar(price::Float32, low::Real, high::Real) = ((low) <= price) && (price <= (high))
@inline _price_in_bar(price::Float32, low::Real, high::Real, boundary::Symbol) = boundary === :high ? (price <= (high)) : ((low) <= price)
@inline _absrelpricedelta(a::Real, b::Real) = abs((a) - (b)) / max(abs((b)), 1f-6)

" true if candidate > 0 and either current <= 0 or relative price delta exceeds minpricedelta"
@inline function _should_update_price(current::Real, candidate::Real, minpricedelta::Float32)
    if candidate <= 0f0
        return false
    end
    if current <= 0f0 || minpricedelta <= 0f0
        return true
    end
    return _absrelpricedelta(candidate, current) > minpricedelta
end

"""
    _enforce_reversal_limit_ordering!(cols, ix)

Make the two limits of a coupled reversal consistent on row `ix`.

A reversal is a held position plus a pending open on the opposite side: long position +
`so_amount`, or short position + `lo_amount`. Both legs can match within the same candle,
and the bar gives no execution order, so the close leg must be placed such that it cannot
match later than the open leg - otherwise the reversal would appear to hold both sides at
once, which `_validate_row_consistency` rejects.

- long position with pending short open: the price rises into both, so `lc_limit` is pulled
  down to `min(lc_limit, so_limit)`.
- short position with pending long open: the price falls into both, so `sc_limit` is pushed
  up to `max(sc_limit, lo_limit)`.

A pair with only one of the two limits set is incomplete guidance, so both are cleared
rather than left half-armed. Rows without a coupled reversal are untouched.

The order amounts are carried forward, not decided on this row: replay copies them in
`_rowtakeover!` and live re-adopts them from the still-resting order during the Xch sync,
both before the algorithm runs. So this fires from the tick *after* an open was requested;
the requesting row itself is coupled directly by the open branch of `gain_limit_reversal!`.
"""
function _enforce_reversal_limit_ordering!(cols::TSM.TradesColumns, ix::Integer)
    if (cols.lp_amount[ix] > 0f0) && (cols.so_amount[ix] > 0f0)
        lc_limit = cols.lc_limit[ix]
        so_limit = cols.so_limit[ix]
        if (lc_limit == 0f0) || (so_limit == 0f0)
            cols.lc_limit[ix] = 0f0
            cols.so_limit[ix] = 0f0
        else
            cols.lc_limit[ix] = min(lc_limit, so_limit)
        end
    end

    if (cols.sp_amount[ix] > 0f0) && (cols.lo_amount[ix] > 0f0)
        sc_limit = cols.sc_limit[ix]
        lo_limit = cols.lo_limit[ix]
        if (sc_limit == 0f0) || (lo_limit == 0f0)
            cols.sc_limit[ix] = 0f0
            cols.lo_limit[ix] = 0f0
        else
            cols.sc_limit[ix] = max(sc_limit, lo_limit)
        end
    end
    return nothing
end

abstract type AbstractAlgorithmConfig end

"Trades `triggered` level: no algorithm condition fired on the row."
const TRIGGER_NONE = "none"
"Trades `triggered` level: gain-limit reversal long open branch armed an entry limit."
const TRIGGER_GLR_LONGOPEN = "glr_longopen"
"Trades `triggered` level: long open signal downgraded to `longhold` by `openthreshold`."
const TRIGGER_GLR_LONGBELOWTHRESHOLD = "glr_longbelowthreshold"
"Trades `triggered` level: gain-limit reversal short open branch armed an entry limit."
const TRIGGER_GLR_SHORTOPEN = "glr_shortopen"
"Trades `triggered` level: short open signal downgraded to `shorthold` by `openthreshold`."
const TRIGGER_GLR_SHORTBELOWTHRESHOLD = "glr_shortbelowthreshold"
"Trades `triggered` level: aged long take-profit limit changed."
const TRIGGER_GLR_AGEDLONGCLOSE = "glr_agedlongclose"
"Trades `triggered` level: aged short take-profit limit changed."
const TRIGGER_GLR_AGEDSHORTCLOSE = "glr_agedshortclose"
"Trades `triggered` level: long stop-loss limit changed due to the ratchet."
const TRIGGER_GLR_LONGRATCHET = "glr_longratchet"
"Trades `triggered` level: short stop-loss limit changed due to the ratchet."
const TRIGGER_GLR_SHORTRATCHET = "glr_shortratchet"
"Trades `triggered` level: long take-profit and ratcheted stop-loss limits changed together."
const TRIGGER_GLR_LONGCLOSERATCHET = "glr_longclose_ratchet"
"Trades `triggered` level: short take-profit and ratcheted stop-loss limits changed together."
const TRIGGER_GLR_SHORTCLOSERATCHET = "glr_shortclose_ratchet"
"Trades `triggered` level: regression gates vetoed a long open signal."
const TRIGGER_GLRBR_LONGGATEBLOCKED = "glrbr_longgateblocked"
"Trades `triggered` level: regression gates vetoed a short open signal."
const TRIGGER_GLRBR_SHORTGATEBLOCKED = "glrbr_shortgateblocked"

"""Record `trigger` as the last fired algorithm condition of Trades row `ix`.

Convention: last write wins. Rows start at `TRIGGER_NONE`; each condition marks itself at
the point it fires, so the row ends up with the final condition of its evaluation chain.
Evaluation counts trigger frequencies via `combine(groupby(tradedf, :triggered), nrow)`."""
@inline function marktrigger!(cols::TSM.TradesColumns, ix::Integer, trigger::String)
    TSM.setcategorical!(cols.triggered, ix, trigger)
    return nothing
end

"""
Configuration specific to the gain-limit reversal algorithms.

- maxwindow is the maximum age of a position in minutes before it is considered for trailing close-limit adjustments.
- openthreshold is the minimum classifier score of an open signal required to open a position.
- buygain is the relative offset of the entry limit from the current price: below
  the current price for long entries and above it for short entries.
- sellgain is the relative take-profit offset from the current price: above the
  current price for long positions and below it for short positions.
- incrementgain is the incremental gain used for adjusting trailing limits in case of additional open signals after a position has already been opened.
- stoploss is the maximum acceptable loss before closing a position.
- minpricedelta is the minimum price change considered significant for triggering actions.
- exitwindow is the number of trailing minutes whose high (long) / low (short) becomes the new close-limit once a position has aged past maxwindow without reaching its target.
- makerfee is the maker fee of the StrategyConfig this algorithm runs under. It is used to determine fallback stoploss limits for a profit neutral exit.
"""
Base.@kwdef struct GainLimitReversalConfig <: AbstractAlgorithmConfig
    maxwindow::Int = 4 * 60
    openthreshold::Float32 = 0.6f0
    buygain::Float32 = 0.001f0
    sellgain::Float32 = 0.01f0
    incrementgain::Float32 = 0.003f0
    stoploss::Float32 = 0.05f0
    minpricedelta::Float32 = 0.001f0
    # Number of trailing minutes whose high (long) / low (short) becomes the new close-limit
    # once a position has aged past maxwindow without reaching its target - see _agedcloselimit.
    exitwindow::Int = 5
    # Must match the maker fee of the StrategyConfig this algorithm runs under - the
    # algorithm only receives algorithmconfig, so the fee needed for the profit-neutral
    # floor and stop-loss ratchet below is duplicated here rather than threaded through.
    makerfee::Float32 = 0f0
end

"""
Gain-limit reversal configuration gated by regression distance and trend.

- only buy if relative price diff between current and triggerregrwindow head price is larger than triggerdist (below trend for long, above trend for short)
    - `triggerdist` is the minimum relative price difference from triggerregrwindow regression line endpoint to trigger a buy/sell
    - `triggerregrwindow` is the length of the trigger regression window in minutes. If 0, the trigger regression window is disabled.
- only buy if the trend gain over the trendregrwindow > -trendgainthreshold for long and < trendgainthreshold for short
    - `trendregrwindow` is the length of the trend regression window in minutes. If 0, the trend regression window is disabled.
    - `trendgainthreshold` is the minimum trend gain required to trigger a buy/sell, measured in relative gain per hour.
"""
Base.@kwdef struct GainLimitReversalBelowRegressionConfig <: AbstractAlgorithmConfig
    gainlimit::GainLimitReversalConfig = GainLimitReversalConfig()
    triggerdist::Float32 = 0f0 # measured as relative price difference from triggerregrwindow regression line endpoint
    triggerregrwindow::Int = 4 * 60 # if 0, the trigger regression window is disabled
    trendregrwindow::Int = 4 * 60 # if 0, the trend regression window is disabled
    trendgainthreshold::Float32 = 0f0 # measured in relative gain per hour
    function GainLimitReversalBelowRegressionConfig(gainlimit, triggerdist, triggerregrwindow, trendregrwindow, trendgainthreshold)
        @assert triggerdist >= 0f0 "triggerdist=$(triggerdist) must be nonnegative"
        @assert triggerregrwindow >= 0 "triggerregrwindow=$(triggerregrwindow) must be nonnegative"
        @assert trendregrwindow >= 0 "trendregrwindow=$(trendregrwindow) must be nonnegative"
        @assert trendgainthreshold >= 0f0 "trendgainthreshold=$(trendgainthreshold) must be nonnegative"
        return new(gainlimit, triggerdist, triggerregrwindow, trendregrwindow, trendgainthreshold)
    end
end

"""Immutable runtime, execution, and risk configuration shared by algorithms."""
Base.@kwdef struct StrategyConfig
    classifier::Union{Nothing, Classify.AbstractClassifier} = nothing
    algorithm::Function = gain_limit_reversal!
    makerfee::Float32 = 0f0
    takerfee::Float32 = 0f0
    # When true, open/close limit orders are submitted post-only: if the exchange would
    # otherwise execute one as taker (price already crosses the market), the adapter
    # corrects the limit to the nearest valid maker price instead of taking or rejecting it.
    enforcemakerlimits::Bool = false
    algorithmconfig::AbstractAlgorithmConfig = GainLimitReversalConfig()
    # Quote budget per lane. An open lane position consumes it, so a lane can only be topped
    # up while its invested quote stays below this; equal-to-one-open budget yields exactly
    # one open per gain segment.
    maxbudgetquote::Float32 = 200f0
    # Smallest order the exchange accepts. Without it, a lane sitting at its budget posts
    # float-residue dust orders that pollute position and gain accounting.
    minorderquote::Float32 = 10f0
    # Maximum ratio of one asset's value to the total portfolio value.
    maxassetfraction::Float32 = 0.1f0
end

"""Per-trading-pair runtime state holder used by `TsCache`.

OHLCV prices (`close`, `high`, `low`) are stored directly in `tradesdf` as Xch-owned
columns and are not duplicated here."""
Base.@kwdef mutable struct TsTp
    pair::String
    tradesdf::DataFrame = DataFrame()
    last_update_dt::Union{Nothing, DateTime} = nothing
end

"""
Internal runtime cache for the Phase 2 Trades DataFrame architecture.

`TsCache` keeps pair-scoped runtime references while `Xch` remains owner of the
mutable per-pair Trades DataFrames.
"""
mutable struct TsCache
    pairs::Dict{String, TsTp}
    accepted::Set{String}
    cfg::StrategyConfig
    source::String
end

@inline function _strategy_with_classifier(spec::StrategyConfig, classifier::Classify.AbstractClassifier)::StrategyConfig
    # Field-generic copy so a new StrategyConfig field is never silently dropped here.
    fields = NamedTuple{fieldnames(StrategyConfig)}(map(f -> getfield(spec, f), fieldnames(StrategyConfig)))
    return StrategyConfig(; merge(fields, (classifier=classifier,))...)
end

@inline function _strategyclassifier(rt::TsCache)::Classify.AbstractClassifier
    classifier = rt.cfg.classifier
    @assert !isnothing(classifier) "StrategyConfig.classifier must be configured for TsCache runtime"
    return classifier
end

"Build TsCache with explicit classifier wiring from argument or strategy config."
function TsCache(; classifier::Union{Nothing, Classify.AbstractClassifier}=nothing, strategy::Any=nothing, source::AbstractString="manual")
    raw_template = isnothing(strategy) ? StrategyConfig() : strategy
    resolved_template = raw_template isa StrategyConfig ? raw_template : throw(ArgumentError("strategy template must be TradingStrategy.StrategyConfig, got $(typeof(raw_template))"))
    resolved_classifier = !isnothing(classifier) ? classifier : resolved_template.classifier
    !isnothing(resolved_classifier) || throw(ArgumentError("TsCache requires a classifier via classifier keyword or strategy.classifier"))
    configured_strategy = _strategy_with_classifier(resolved_template, resolved_classifier)
    return TsCache(Dict{String, TsTp}(), Set{String}(), configured_strategy, String(source))
end

"Build TsCache from a trading strategy context reference (see `TS_CONFIGS`), loading its adapted classifier."
function TsCache(tsref::AbstractString; source::AbstractString="manual")
    return TsCache(strategy=strategyconfig(tsref), source=source)
end

"Return canonical trading-pair key for TsCache pair state lookups."
function tspairkey(base::AbstractString, quotecoin::AbstractString=EnvConfig.pairquote)::String
    return uppercase(String(base)) * uppercase(String(quotecoin))
end

"Return TsCache pair-state entry for one pair, creating an empty entry when missing."
function getpairstate!(ts::TsCache, pair::AbstractString)::TsTp
    key = uppercase(String(pair))
    return get!(ts.pairs, key) do
        TsTp(pair=key)
    end
end

"Return TsCache pair-state entry for one `(base, quotecoin)` pair."
function getpairstate!(ts::TsCache, base::AbstractString, quotecoin::AbstractString)::TsTp
    return getpairstate!(ts, tspairkey(base, quotecoin))
end

"Return currently tracked pair keys in deterministic sorted order."
function pairkeys(ts::TsCache)::Vector{String}
    return sort!(collect(keys(ts.pairs)))
end

"Drop one pair from TsCache pair-state map."
function droppair!(ts::TsCache, pair::AbstractString)::Nothing
    delete!(ts.pairs, uppercase(String(pair)))
    return nothing
end

"Synchronize one TsCache pair entry to the Xch-owned mutable Trades DataFrame."
function syncpairtrades!(ts::TsCache, xc::Xch.XchCache, pair::AbstractString; datetime::Union{Nothing, DateTime}=nothing)::TsTp
    tp = getpairstate!(ts, pair)
    tp.tradesdf = TSM.trades(xc.tsm, pair)
    tp.last_update_dt = datetime
    return tp
end

"Synchronize one TsCache pair entry to the Xch-owned mutable Trades DataFrame."
function syncpairtrades!(ts::TsCache, xc::Xch.XchCache, base::AbstractString, quotecoin::AbstractString; datetime::Union{Nothing, DateTime}=nothing)::TsTp
    pair = tspairkey(base, quotecoin)
    tp = getpairstate!(ts, pair)
    tp.tradesdf = TSM.trades(xc.tsm, base, quotecoin)
    tp.last_update_dt = datetime
    return tp
end

"Return true when TsCache currently tracks one pair state entry."
function haspairstate(ts::TsCache, pair::AbstractString)::Bool
    return haskey(ts.pairs, uppercase(String(pair)))
end

"""Return an empty gain dataframe with the canonical Trade-consumed schema."""
function emptygaindf()::DataFrame
    return DataFrame(
        trend=TrendPhase[],
        samplecount=Int[],
        minutes=Int[],
        gain=Float32[],
        gainfee=Float32[],
        startdt=DateTime[],
        enddt=DateTime[],
        startix=Int[],
        endix=Int[],
    )
end

"Return default execution-state reconciliation payload used by runtime strategy evaluation."
function defaultreconciliationinput()
    return (
        has_long_open=false,
        long_avg_entry=0f0,
        long_open_ix=0,
        has_short_open=false,
        short_avg_entry=0f0,
        short_open_ix=0,
    )
end

function _normalizereconciliationinput(reconciliation)
    if isnothing(reconciliation)
        return defaultreconciliationinput()
    end
    return (
        has_long_open=Bool(getproperty(reconciliation, :has_long_open)),
        long_avg_entry=(getproperty(reconciliation, :long_avg_entry)),
        long_open_ix=Int(getproperty(reconciliation, :long_open_ix)),
        has_short_open=Bool(getproperty(reconciliation, :has_short_open)),
        short_avg_entry=(getproperty(reconciliation, :short_avg_entry)),
        short_open_ix=Int(getproperty(reconciliation, :short_open_ix)),
    )
end

acceptedbases(rt::TsCache)::Set{String} = copy(rt.accepted)

"""Return active strategy regression windows; algorithms without regressions need none."""
_strategyregressionwindows(::AbstractAlgorithmConfig)::Vector{Int} = Int[]

"""Return the unique enabled distance/trend regression windows."""
function _strategyregressionwindows(cfg::GainLimitReversalBelowRegressionConfig)::Vector{Int}
    return unique(filter(>(0), [cfg.triggerregrwindow, cfg.trendregrwindow]))
end

"Return the desired OHLCV history in minutes for classifier and active strategy regressions."
function requiredhistoryminutes(rt::TsCache)::Int
    return max(Classify.requiredminutes(_strategyclassifier(rt)), maximum(_strategyregressionwindows(rt.cfg.algorithmconfig); init=0))
end

"""Attach a base once with its strategy-only regressions registered before initialization."""
function _attachclassifierbase!(rt::TsCache, ohlcv::Ohlcv.OhlcvData)::Nothing
    classifier = _strategyclassifier(rt)
    basekey = uppercase(String(ohlcv.base))
    windows = _strategyregressionwindows(rt.cfg.algorithmconfig)
    @assert isempty(windows) || classifier isa Classify.TrendClassifier001 "strategy regressions windows=$(windows) require TrendClassifier001; classifier=$(typeof(classifier))"
    if !(basekey in Set{String}(uppercase.(String.(Classify.bases(classifier)))))
        if isempty(windows)
            Classify.addbase!(classifier, ohlcv)
        else
            Classify.addbase!(classifier, ohlcv; regressionwindows=windows)
        end
    end
    Classify.supplement!(classifier)
    if !isempty(windows)
        featcfg = Classify.featconfig(classifier, basekey)
        @assert featcfg isa Features.Features006 "strategy regression base=$(basekey) requires Features006 after supplementation; config=$(typeof(featcfg)), windows=$(windows)"
        for window in windows
            @assert ("ry+$(window)" in names(featcfg.fdfno)) && ("rg+$(window)" in names(featcfg.fdfno)) "strategy regression window=$(window) not initialized for base=$(basekey); register before base initialization, columns=$(names(featcfg.fdfno))"
        end
    end
    return nothing
end

"""Require full source history for active replay regressions, including parent OHLCV behind views."""
function _checkreplayregressionhistory(rt::TsCache, ohlcv::Ohlcv.OhlcvData, datetime::DateTime)::Nothing
    windows = _strategyregressionwindows(rt.cfg.algorithmconfig)
    isempty(windows) && return nothing
    odf = parent(Ohlcv.dataframe(ohlcv))
    required = requiredhistoryminutes(rt)
    @assert nrow(odf) > 1 && odf[1, :opentime] <= datetime - Minute(required) "replay base=$(ohlcv.base) requires $(required) minutes of classifier/strategy history before $(datetime); available start=$(nrow(odf) == 0 ? nothing : odf[1, :opentime]), windows=$(windows)"
    return nothing
end

"""Attach one base's OHLCV to the runtime classifier and bring its feature config current.

`datetime` is the first replay evaluation time (defaults to the last visible sample).
Active regressions require full source history before that time.
The live path does this implicitly in `acceptbase!`, but replay drivers must attach
the base explicitly for zero-score classification and strategy regression guidance,
including when labels/scores are already populated. Replay drivers call this per pair
and release it again with `dropbase!`."""
function addclassifierbase!(rt::TsCache, ohlcv::Ohlcv.OhlcvData; datetime::DateTime=Ohlcv.dataframe(ohlcv)[end, :opentime])::Nothing
    _checkreplayregressionhistory(rt, ohlcv, datetime)
    _attachclassifierbase!(rt, ohlcv)
    return nothing
end

"Drop one base from TsCache, including classifier and cached pair state."
function dropbase!(rt::TsCache, base::AbstractString)::Nothing
    basekey = uppercase(String(base))
    classifier = _strategyclassifier(rt)
    try
        Classify.removebase!(classifier, basekey)
    catch
    end
    droppair!(rt, tspairkey(basekey, EnvConfig.pairquote))
    delete!(rt.accepted, basekey)
    return nothing
end

"Reset TsCache runtime, clearing accepted bases and cached classifier/gate state."
function reset!(rt::TsCache)::Nothing
    empty!(rt.pairs)
    empty!(rt.accepted)
    classifier = _strategyclassifier(rt)
    try
        Classify.removebase!(classifier, nothing)
    catch
    end
    return nothing
end

"Apply a strategy-spec template to TsCache and clear derived cached state."
function apply_strategy!(rt::TsCache, strategy::StrategyConfig; source::AbstractString="manual")::Nothing
    classifier = !isnothing(strategy.classifier) ? strategy.classifier : _strategyclassifier(rt)
    rt.cfg = _strategy_with_classifier(strategy, classifier)
    rt.source = String(source)
    empty!(rt.pairs)
    empty!(rt.accepted)
    try
        Classify.removebase!(classifier, nothing)
    catch
    end
    return nothing
end

"Return the per-base classifier gate state, creating an empty one when needed."
function _lastopentrade_dt(tradesdf::AbstractDataFrame)::Union{Nothing, DateTime}
    (:lastopentrade in propertynames(tradesdf)) || return nothing
    for ix in nrow(tradesdf):-1:1
        dt = tradesdf[ix, :lastopentrade]
        ismissing(dt) || return dt
    end
    return nothing
end

"Return the earliest usable start date for one base, or `nothing` when the base is not acceptable for the current runtime."
function acceptbase!(rt::TsCache, xc::Xch.XchCache, base::AbstractString; datetime::DateTime, updatecache::Bool=false)::Union{Nothing, DateTime}
    basekey = uppercase(String(base))
    haskey(xc.bases, basekey) || return nothing

    ohlcv = Xch.getohlcv(xc, basekey)
    odf = Ohlcv.dataframe(ohlcv)
    rowcount = size(odf, 1)
    rowcount > 0 || return nothing

    replay = !isnothing(xc.enddt)
    replay && _checkreplayregressionhistory(rt, ohlcv, datetime)
    required_minutes = replay ? requiredhistoryminutes(rt) : Classify.requiredminutes(_strategyclassifier(rt))
    startdt = datetime - Minute(required_minutes)
    if parent(odf)[1, :opentime] > startdt
        return nothing
    end

    classifier = _strategyclassifier(rt)
    if !replay && !(basekey in Classify.bases(classifier)) && !isempty(_strategyregressionwindows(rt.cfg.algorithmconfig)) &&
        parent(odf)[1, :opentime] > datetime - Minute(requiredhistoryminutes(rt))
        @info "Initializing strategy regressions with partial live history; supplementation will extend them as samples arrive" base=basekey windows=_strategyregressionwindows(rt.cfg.algorithmconfig) available_start=parent(odf)[1, :opentime] datetime
    end
    _attachclassifierbase!(rt, ohlcv)
    updatecache && Classify.writetargetsfeatures(classifier)

    accepted = Set{String}(uppercase.(String.(Classify.bases(classifier))))
    if !(basekey in accepted)
        dropbase!(rt, basekey)
        return nothing
    end

    push!(rt.accepted, basekey)
    syncpairtrades!(rt, xc, basekey, EnvConfig.pairquote; datetime=datetime)
    return startdt
end

"Prepare TsCache for requested bases using available OHLCV data and update accepted set."
function preparebases!(rt::TsCache, xc::Xch.XchCache, bases::AbstractVector{<:AbstractString}; datetime::DateTime, updatecache::Bool=false)::Nothing
    wanted = Set{String}(uppercase.(String.(bases)))
    classifier = _strategyclassifier(rt)

    loaded = Set{String}(uppercase.(String.(Classify.bases(classifier))))
    for stale in sort!(collect(setdiff(union(rt.accepted, loaded), wanted)))
        dropbase!(rt, stale)
    end

    accepted = Set{String}()
    for base in sort!(collect(wanted))
        startdt = acceptbase!(rt, xc, base; datetime=datetime, updatecache=updatecache)
        isnothing(startdt) && continue
        push!(accepted, base)
    end

    rt.accepted = accepted
    for base in sort!(collect(rt.accepted))
        syncpairtrades!(rt, xc, base, EnvConfig.pairquote; datetime=datetime)
    end
    return nothing
end

"Update one base row in the Xch-owned trades dataframe using TsCache runtime state."
function gettradesrow!(rt::TsCache, xc::Xch.XchCache, base::AbstractString, datetime::DateTime; reconciliation=nothing)::Union{Nothing, NamedTuple}
    basekey = uppercase(String(base))
    if !haskey(xc.bases, basekey)
        (EnvConfig.verbosity >= 1) && @warn "base OHLCV unavailable in exchange cache; skipping gettradesrow!" base=basekey
        return nothing
    end

    startdt = acceptbase!(rt, xc, basekey; datetime=datetime, updatecache=false)
    isnothing(startdt) && return nothing

    ohlcv = Xch.getohlcv(xc, basekey)
    spec = rt.cfg

    rowix = ohlcv.ix
    odf = Ohlcv.dataframe(ohlcv)
    @assert (1 <= rowix <= size(odf, 1)) "rowix=$(rowix) out of bounds for ohlcv rows=$(size(odf, 1))"
    closeprice = odf[rowix, :close]
    opentime = odf[rowix, :opentime]

    _ = reconciliation

    syncpairtrades!(rt, xc, basekey, EnvConfig.pairquote; datetime=datetime)
    row = TSM.ensuretradesrow!(xc.tsm, basekey, EnvConfig.pairquote, opentime)
    tdf = row.tradesdf
    trowix = Int(row.rowix)

    # Classification is performed in gain_limit_reversal! when row score is zero.
    TSM.settrades_label!(tdf, trowix, ignore)
    TSM.settrades_score!(tdf, trowix, 0f0)
    TSM.settrades_close!(tdf, trowix, closeprice)

    # One tick per minute, so resolving handles here costs nothing and keeps live and
    # replay on the same strategy implementation.
    spec.algorithm(spec.algorithmconfig, spec.classifier, TSM.TradesColumns(tdf), trowix)

    return (
        base=basekey,
        datetime=datetime,
        tradesdf=tdf,
        rowix=trowix,
        probability=(tdf[trowix, :score]),
        configid=0,
        source=:tradingstrategy,
    )
end

"Update requested bases in Xch-owned trades dataframes using TsCache runtime state."
function gettradesrows!(rt::TsCache, xc::Xch.XchCache, bases::AbstractVector{<:AbstractString}, datetime::DateTime; reconciliation_by_base::AbstractDict=Dict{String, Any}())::Vector{NamedTuple}
    rows = NamedTuple[]
    for base in bases
        basekey = uppercase(String(base))
        recon = get(reconciliation_by_base, basekey, defaultreconciliationinput())
        rowmeta = gettradesrow!(rt, xc, basekey, datetime; reconciliation=recon)
        isnothing(rowmeta) || push!(rows, rowmeta)
    end
    return rows
end

@inline _hasguidance(openlimit, closelimit) = (openlimit > 0) && (closelimit > 0)
@inline _openlimitactive(openlimit) = openlimit > 0

" number of minutes exceeding cfg.maxwindow since lastopentrade; 0 if within maxwindow or no lastopentrade"
function _limitreductionminutes(cfg::GainLimitReversalConfig, cols::TSM.TradesColumns, ix::Integer)
    if (cols.label[ix] in (longopen, longstrongopen, shortopen, shortstrongopen)) || ismissing(cols.lastopentrade[ix])
        return 0
    else
        elapsed_minutes = Int(div(Dates.value(cols.opentime[ix] - cols.lastopentrade[ix]), 60000)) # DateTime difference is in milliseconds
        return elapsed_minutes - Int(cfg.maxwindow)
    end
end

"Return the close-limit target for a new open.

The initial close target is anchored on `sellgain`. On subsequent opens the target is only
ever nudged by the smaller `incrementgain` step, and only when doing so raises the gain
(moves the target further from `closeprice`); it never regresses toward `closeprice`.
`incrementgain == 0f0` therefore keeps the original sellgain-based target for the whole
trade, which is the safest, most likely-to-be-hit setting."
@inline function _open_close_limit(cfg::GainLimitReversalConfig, closeprice::Float32, updown::Targets.TrendPhase, activeclose::Float32)
    if updown == up
        default_target = closeprice * (1f0 + cfg.sellgain)
        activeclose <= 0f0 && return default_target
        candidate = closeprice * (1f0 + cfg.incrementgain)
        return candidate > activeclose ? candidate : activeclose
    elseif updown == down
        default_target = closeprice * (1f0 - cfg.sellgain)
        activeclose <= 0f0 && return default_target
        candidate = closeprice * (1f0 - cfg.incrementgain)
        return candidate < activeclose ? candidate : activeclose
    else
        return 0f0
    end
end

"""Reduced close-limit candidate for a position that has aged past `cfg.maxwindow` minutes
since its last open without reaching its take-profit.

This never raises the target - raising is reserved for open signals via `_open_close_limit`.
Instead it pulls the target toward a more easily reachable level: the highest high (long) /
lowest low (short) observed over the last `cfg.exitwindow` minutes, reflecting that price
recently failed to reach the current target. The candidate is only applied if it moves the
close limit by more than `cfg.minpricedelta` and stays on the correct side of the stop-loss
leg `stoplimit`; otherwise `currentclose` is kept unchanged."""
function _agedcloselimit(cfg::GainLimitReversalConfig, cols::TSM.TradesColumns, ix::Integer, updown::Targets.TrendPhase, currentclose::Float32, stoplimit::Float32)::Float32
    windowstart = clamp(ix - cfg.exitwindow + 1, 1, ix)
    if updown == up
        candidate = maximum(@view cols.high[windowstart:ix])
        valid = (stoplimit <= 0f0) || (candidate > stoplimit)
        return (valid && (_absrelpricedelta(candidate, currentclose) > cfg.minpricedelta)) ? candidate : currentclose
    elseif updown == down
        candidate = minimum(@view cols.low[windowstart:ix])
        valid = (stoplimit <= 0f0) || (candidate < stoplimit)
        return (valid && (_absrelpricedelta(candidate, currentclose) > cfg.minpricedelta)) ? candidate : currentclose
    else
        return currentclose
    end
end

" stop-loss price of a close bracket relative to the same reference price as the take-profit leg"
function _stopprice(cfg::GainLimitReversalConfig, refprice::Float32, updown::Targets.TrendPhase)
    ((cfg.stoploss <= 0f0) || (refprice <= 0f0)) && return 0f0
    if updown == up
        return refprice * (1f0 - cfg.stoploss)
    elseif updown == down
        return refprice * (1f0 + cfg.stoploss)
    else
        return 0f0
    end
end

"""Tighten (never loosen) a stop-loss once the bar's conservative extreme has moved favorably
past whole multiples of `cfg.makerfee` away from `pavg`: to `pavg*(1±makerfee)` once cleared
`pavg*(1±2*makerfee)`, then to `pavg*(1±2*makerfee)` (round-trip-fee-neutral) once cleared
`pavg*(1±3*makerfee)`. Long uses the bar low as the conservative confirmation that price
stayed above the threshold for the whole bar; short mirrors this with the bar high staying
below it. `priorstop` (the stop already carried over from the previous row) keeps a stage
locked in even on a later bar that no longer clears its threshold. A nonpositive configured
`stoploss` disables the stop leg and its ratchet."""
function _ratchet_stoploss(cfg::GainLimitReversalConfig, low::Float32, high::Float32, updown::Targets.TrendPhase, pavg::Float32, stoplimit::Float32, priorstop::Float32)::Float32
    cfg.stoploss <= 0f0 && return 0f0
    ((cfg.makerfee > 0f0) && (pavg > 0f0)) || return stoplimit
    tightened = stoplimit
    if updown == up
        if low > pavg * (1f0 + 3f0 * cfg.makerfee)
            tightened = max(tightened, pavg * (1f0 + 2f0 * cfg.makerfee))
        elseif low > pavg * (1f0 + 2f0 * cfg.makerfee)
            tightened = max(tightened, pavg * (1f0 + cfg.makerfee))
        end
        return priorstop > 0f0 ? max(tightened, priorstop) : tightened
    elseif updown == down
        if high < pavg * (1f0 - 3f0 * cfg.makerfee)
            tightened = min(tightened, pavg * (1f0 - 2f0 * cfg.makerfee))
        elseif high < pavg * (1f0 - 2f0 * cfg.makerfee)
            tightened = min(tightened, pavg * (1f0 - cfg.makerfee))
        end
        return priorstop > 0f0 ? min(tightened, priorstop) : tightened
    else
        return stoplimit
    end
end

"""Write both legs of a close bracket: the take-profit `closelimit` and the stop-loss leg
derived from the same `refprice`, keeping both legs at a consistent distance from the reference.

A zero `closelimit` requests an immediate maker close and keeps the stop leg in place; the stop
is only dropped when no position is held on that side. When a position is held, the plain
`refprice`-relative stop is additionally ratcheted toward `pavg` via `_ratchet_stoploss`.
A ratchet-induced stop change records a side-specific trigger; if the take-profit limit
also changes in this update, a combined trigger is recorded instead."""
function _setclosebracket!(cfg::GainLimitReversalConfig, cols::TSM.TradesColumns, ix::Integer, label, refprice::Float32, closelimit::Float32)
    if label == longclose
        hasposition = cols.lp_amount[ix] > 0f0
        previousclose, previousstop = cols.lc_limit[ix], cols.lcsl_limit[ix]
        basestop = hasposition ? _stopprice(cfg, refprice, up) : 0f0
        stoplimit = hasposition ? _ratchet_stoploss(cfg, cols.low[ix], cols.high[ix], up, cols.lol_pavg[ix], basestop, previousstop) : 0f0
        cols.lc_limit[ix] = closelimit
        cols.lcsl_limit[ix] = stoplimit
    else
        hasposition = cols.sp_amount[ix] > 0f0
        previousclose, previousstop = cols.sc_limit[ix], cols.scsl_limit[ix]
        basestop = hasposition ? _stopprice(cfg, refprice, down) : 0f0
        stoplimit = hasposition ? _ratchet_stoploss(cfg, cols.low[ix], cols.high[ix], down, cols.sol_pavg[ix], basestop, previousstop) : 0f0
        cols.sc_limit[ix] = closelimit
        cols.scsl_limit[ix] = stoplimit
    end
    if hasposition && !isequal(stoplimit, basestop) && !isequal(stoplimit, previousstop)
        closechanged = !isequal(closelimit, previousclose)
        trigger = if label == longclose
            closechanged ? TRIGGER_GLR_LONGCLOSERATCHET : TRIGGER_GLR_LONGRATCHET
        else
            closechanged ? TRIGGER_GLR_SHORTCLOSERATCHET : TRIGGER_GLR_SHORTRATCHET
        end
        marktrigger!(cols, ix, trigger)
    end
    return nothing
end

function _get_classifier_result!(classifier, cols::TSM.TradesColumns, ix::Integer)
    @assert !isnothing(classifier) "classifier must be configured for classifier fallback at ix=$(ix)"

    pair = cols.pair[ix]
    @assert !ismissing(pair) "tradesdf[ix=$ix, :pair] must be non-missing for classifier fallback"
    bq = Xch.basequote(String(pair))
    basekey = uppercase(String(bq.basecoin))
    datetime = cols.opentime[ix]

    advice = Classify.advice(classifier, basekey, datetime, investment=nothing)
    if isnothing(advice)
        cols.label[ix] = ignore
        cols.score[ix] = 0f0
        return nothing
    end

    cols.label[ix] = advice.tradelabel
    cols.score[ix] = advice.probability
    return advice
end

"""Refresh `lc_limit`/`sc_limit` from the last close price.

Applies whenever a position is held and this tick is not actively deciding a new open
(the open branches handle their own refresh while the order is still resting). Without
this, a position that fills on the same tick its score drops below `openthreshold` would
keep whatever `lc_limit` was carried over from a previous, unrelated position.

Only open signals (via `_open_close_limit`) may raise the target. A hold/close/ignore tick
never raises it: while still within `cfg.maxwindow` since the last open it is left untouched,
and only once aged does `_agedcloselimit` pull it down toward a more reachable recent extreme.
`_setclosebracket!` is still called unconditionally so the stop-loss leg keeps refreshing
(and ratcheting) every tick.

`applyreduction=false` suppresses the aged reduction: a tick whose incoming label was still
`longopen`/`shortopen` (score just dipped below threshold) is not an aged position in that
sense, even if `lastopentrade` happens to be old.

An aged take-profit limit change marks `TRIGGER_GLR_AGEDLONGCLOSE` or
`TRIGGER_GLR_AGEDSHORTCLOSE`; a concurrent ratchet replaces it with a combined trigger.
If both position sides change, the short side is recorded last."""
function _refresh_close_limits!(cfg::GainLimitReversalConfig, cols::TSM.TradesColumns, ix::Integer; applyreduction::Bool=true)
    aged = applyreduction && (_limitreductionminutes(cfg, cols, ix) > 0)
    closeprice = cols.close[ix]
    if cols.lp_amount[ix] > 0f0
        lc_previous = cols.lc_limit[ix]
        lc_new = aged ? _agedcloselimit(cfg, cols, ix, up, lc_previous, cols.lcsl_limit[ix]) : lc_previous
        aged && !isequal(lc_new, lc_previous) && marktrigger!(cols, ix, TRIGGER_GLR_AGEDLONGCLOSE)
        _setclosebracket!(cfg, cols, ix, longclose, closeprice, lc_new)
    end
    if cols.sp_amount[ix] > 0f0
        sc_previous = cols.sc_limit[ix]
        sc_new = aged ? _agedcloselimit(cfg, cols, ix, down, sc_previous, cols.scsl_limit[ix]) : sc_previous
        aged && !isequal(sc_new, sc_previous) && marktrigger!(cols, ix, TRIGGER_GLR_AGEDSHORTCLOSE)
        _setclosebracket!(cfg, cols, ix, shortclose, closeprice, sc_new)
    end
    return nothing
end

"""
    gain_limit_reversal!(cfg, cols, ix)

Limit-reversal lane update: decide the resting order limits of Trades row `ix` from that
row's label/score and the limits carried over from row `ix-1`. Mutates row `ix` in place
and returns `nothing`.

Steps:

1. **Classification.** A `score` of `0f0` is the "not yet classified" sentinel of the live
   path, so `label`/`score` are filled from `cfg.classifier` first. Replay rows arrive
   prepopulated and skip this.
2. **Carry over.** `lo_limit`, `lc_limit`, `so_limit`, `sc_limit` and the two stop legs
   `lcsl_limit`/`scsl_limit` are inherited from row `ix-1` (zero on the first row), so a
   resting order survives ticks that decide nothing new.
3. **Open branch** (label `longopen`/`longstrongopen`, mirrored for the short side):
   - `score >= cfg.openthreshold`: place the open limit one `cfg.buygain` below (long) or
     above (short) the last close, anchor the matching close bracket (take profit at
    `cfg.sellgain`, stop at `cfg.stoploss`) at the same close, and clear the opposite
     open limit. If an opposite position is still held, its close limit is coupled to this
     open limit so the reversal closes and reopens at one price.
   - `score < cfg.openthreshold`: the intent is downgraded to `longhold`/`shorthold` and
     only the close limits are refreshed - not aged, because a position whose score just
     dipped below the threshold is not an aged position.
4. **Otherwise** (hold/close/ignore labels): close limits of held positions are only ever
   refreshed downward once aged past `cfg.maxwindow`, toward the highest high (long) /
   lowest low (short) of the last `cfg.exitwindow` minutes; see `_agedcloselimit`.
5. **Reversal ordering.** Coupled reversal pairs are made consistent: a long close must not
   match later than the short open that replaces it (and mirrored). If one leg of a pair is
   missing, both are cleared.

All price updates pass `cfg.minpricedelta`, so a limit is only rewritten when it moves by
more than that relative distance. Amounts and order status are not touched here; they are
decided afterwards by `_process_advice_row!` (replay) or by `Trade` (live).

Each decision branch records its condition in the `triggered` Trades column via
`marktrigger!` (last write wins), enabling trigger frequency counts during evaluation.
"""
function gain_limit_reversal!(cfg::GainLimitReversalConfig, classifier, cols::TSM.TradesColumns, ix::Integer)
    @assert 1 <= ix <= TSM.tradesrows(cols) "ix=$(ix) out of bounds for trades rows=$(TSM.tradesrows(cols))"
    if cols.score[ix] == 0f0
        _get_classifier_result!(classifier, cols, ix)
    end

    prev = ix - 1
    cols.lo_limit[ix] = ix > 1 ? cols.lo_limit[prev] : 0f0
    cols.lc_limit[ix] = ix > 1 ? cols.lc_limit[prev] : 0f0
    cols.so_limit[ix] = ix > 1 ? cols.so_limit[prev] : 0f0
    cols.sc_limit[ix] = ix > 1 ? cols.sc_limit[prev] : 0f0
    cols.lcsl_limit[ix] = ix > 1 ? cols.lcsl_limit[prev] : 0f0
    cols.scsl_limit[ix] = ix > 1 ? cols.scsl_limit[prev] : 0f0

    closeprice = cols.close[ix]
    if (cols.label[ix] in (longopen, longstrongopen))
        if (cols.score[ix] >= cfg.openthreshold)
            marktrigger!(cols, ix, TRIGGER_GLR_LONGOPEN)
            lo_candidate = closeprice * (1f0 - (cfg.buygain))
            if _should_update_price(cols.lo_limit[ix], lo_candidate, cfg.minpricedelta)
                cols.lo_limit[ix] = lo_candidate
            end
            # both bracket legs are anchored at the last close price
            heldlong = cols.lp_amount[ix] > 0f0
            lc_candidate = _open_close_limit(cfg, closeprice, up, heldlong ? cols.lc_limit[ix] : 0f0)
            lc_new = _should_update_price(cols.lc_limit[ix], lc_candidate, cfg.minpricedelta) ? lc_candidate : cols.lc_limit[ix]
            _setclosebracket!(cfg, cols, ix, longclose, closeprice, lc_new)
            cols.so_limit[ix] = 0f0
            _setclosebracket!(cfg, cols, ix, shortclose, closeprice, cols.sp_amount[ix] > 0f0 ? cols.lo_limit[ix] : 0f0)
        else # label below threshold
            cols.label[ix] = longhold
            marktrigger!(cols, ix, TRIGGER_GLR_LONGBELOWTHRESHOLD)
            _refresh_close_limits!(cfg, cols, ix; applyreduction=false)
        end
    elseif (cols.label[ix] in (shortopen, shortstrongopen))
        if (cols.score[ix] >= cfg.openthreshold)
            marktrigger!(cols, ix, TRIGGER_GLR_SHORTOPEN)
            so_candidate = closeprice * (1f0 + (cfg.buygain))
            if _should_update_price(cols.so_limit[ix], so_candidate, cfg.minpricedelta)
                cols.so_limit[ix] = so_candidate
            end
            heldshort = cols.sp_amount[ix] > 0f0
            sc_candidate = _open_close_limit(cfg, closeprice, down, heldshort ? cols.sc_limit[ix] : 0f0)
            sc_new = _should_update_price(cols.sc_limit[ix], sc_candidate, cfg.minpricedelta) ? sc_candidate : cols.sc_limit[ix]
            _setclosebracket!(cfg, cols, ix, shortclose, closeprice, sc_new)
            cols.lo_limit[ix] = 0f0
            _setclosebracket!(cfg, cols, ix, longclose, closeprice, cols.lp_amount[ix] > 0f0 ? cols.so_limit[ix] : 0f0)
        else # label below threshold
            cols.label[ix] = shorthold
            marktrigger!(cols, ix, TRIGGER_GLR_SHORTBELOWTHRESHOLD)
            _refresh_close_limits!(cfg, cols, ix; applyreduction=false)
        end
    else
        _refresh_close_limits!(cfg, cols, ix)
    end

    _enforce_reversal_limit_ordering!(cols, ix)

    return
end


"""Return the per-base feature configuration, or `nothing` if the base was not attached.

Active regression readers assert availability rather than substituting zero guidance."""
function _rowfeatconfig(cfg::GainLimitReversalConfig, classifier, cols::TSM.TradesColumns, ix::Integer)
    isnothing(classifier) && return nothing
    pair = cols.pair[ix]
    ismissing(pair) && return nothing
    return Classify.featconfig(classifier, String(Xch.basequote(String(pair)).basecoin))
end

"""Typed regression columns resolved once, retaining their source timestamp alignment."""
struct RegressionColumns{T<:AbstractVector{DateTime},P<:AbstractVector{Float32},G<:AbstractVector{Float32}}
    opentime::T
    price::P
    gradient::G
end

"""Resolve a configured regression window without per-row DataFrame cell access."""
function _regressioncolumns(featcfg::Features.Features006, window::Integer)
    table = featcfg.fdfno
    @assert !isnothing(table) "regression table unavailable for window=$window"
    price = "ry+$window"
    gradient = "rg+$window"
    @assert hasproperty(table, Symbol(price)) && hasproperty(table, Symbol(gradient)) "regression window=$window unavailable; columns=$(names(table))"
    return RegressionColumns(table[!, :opentime], table[!, price], table[!, gradient])
end

"""Read an exact regression timestamp using typed columns."""
function _regressionvalue(columns::RegressionColumns, dt::DateTime)
    ix = searchsortedfirst(columns.opentime, dt)
    @assert ix <= length(columns.opentime) && columns.opentime[ix] == dt "regression timestamp=$dt unavailable; insertion index=$ix rows=$(length(columns.opentime))"
    return (price=columns.price[ix], gradient=columns.gradient[ix])
end

"""Return undefined guidance as `nothing`, never divide by an invalid endpoint."""
function _regressiondistance(price::Float32, close::Float32)::Union{Float32,Nothing}
    return isfinite(price) && price > 0f0 ? (close - price) / price : nothing
end

"""Return hourly regression gain, rejecting invalid endpoints and gradients."""
function _regressionslope(price::Float32, gradient::Float32)::Union{Float32,Nothing}
    return isfinite(price) && price > 0f0 && isfinite(gradient) ?
        Features.relativegain(price, gradient, 60) : nothing
end

"""Relative distance of the row close to the cfg.maxwindow regression line; negative means below.

Returns `nothing` when the regression endpoint is nonpositive or non-finite. A linear fit
over raw prices legitimately extrapolates below zero during extreme crashes (e.g. OM on
2025-04-13), making the relative distance undefined; callers must treat `nothing` as an
unevaluable gate. Unavailable regressions (base not attached or window not covered) still
assert because they indicate a configuration error."""
function _relative_to_regression(cfg::GainLimitReversalConfig, classifier, cols::TSM.TradesColumns, ix::Integer, window::Integer=cfg.maxwindow)::Union{Float32, Nothing}
    featcfg = _rowfeatconfig(cfg, classifier, cols, ix)
    @assert !isnothing(featcfg) "strategy regression base=$(cols.pair[ix]) unavailable at $(cols.opentime[ix]); window=$(window)"
    @assert featcfg isa Features.Features006 "regression configuration=$(typeof(featcfg)) requires Features006"
    regr = _regressionvalue(_regressioncolumns(featcfg, window), cols.opentime[ix])
    return _regressiondistance(regr.price, cols.close[ix])
end

"""Slope of the `window` regression at the row sample in gain per hour.

Derived from the regression gradient rather than from two prices, so it is the trend of the
fitted line and not a point-to-point difference. Returns `nothing` when the regression
endpoint is nonpositive or the endpoint/gradient is non-finite. Relative gain uses the
fitted start value for normalization; nonpositive endpoints are rejected as unusable
price guidance (extreme crash regimes). Callers must treat
`nothing` as an unevaluable gate. Unavailable regressions still assert because they
indicate a configuration error."""
function _regression_slope_gain_per_hour(cfg::GainLimitReversalConfig, classifier, cols::TSM.TradesColumns, ix::Integer, window::Integer=cfg.maxwindow)::Union{Float32, Nothing}
    featcfg = _rowfeatconfig(cfg, classifier, cols, ix)
    @assert !isnothing(featcfg) "strategy regression base=$(cols.pair[ix]) unavailable at $(cols.opentime[ix]); window=$(window)"
    @assert featcfg isa Features.Features006 "regression configuration=$(typeof(featcfg)) requires Features006"
    regr = _regressionvalue(_regressioncolumns(featcfg, window), cols.opentime[ix])
    return _regressionslope(regr.price, regr.gradient)
end

"""Prealigned replay guidance; equal windows share the same price and gradient arrays."""
struct ReplayRegressionContext{T,U}
    trigger::T
    trend::U
end

"""Align exact regression timestamps once using a forward cursor, without nearest-row fallback."""
function _alignregression(columns::RegressionColumns, times::AbstractVector{DateTime})
    @assert length(columns.opentime) == length(columns.price) == length(columns.gradient) "regression column lengths differ: timestamps=$(length(columns.opentime)) prices=$(length(columns.price)) gradients=$(length(columns.gradient))"
    @assert _strictregimetimes(columns.opentime) "regression timestamps must be sorted and unique; rows=$(length(columns.opentime))"
    @assert issorted(times) "replay timestamps must be sorted; rows=$(length(times))"
    prices = Vector{Float32}(undef, length(times))
    gradients = similar(prices)
    sourceix = isempty(times) ? 1 : searchsortedfirst(columns.opentime, first(times))
    for ix in eachindex(times)
        while sourceix <= length(columns.opentime) && columns.opentime[sourceix] < times[ix]
            sourceix += 1
        end
        @assert sourceix <= length(columns.opentime) && columns.opentime[sourceix] == times[ix] "regression timestamp=$(times[ix]) unavailable; insertion index=$sourceix rows=$(length(columns.opentime))"
        prices[ix] = columns.price[sourceix]
        gradients[ix] = columns.gradient[sourceix]
    end
    return (price=prices, gradient=gradients)
end

"""Resolve enabled replay windows from private guidance tables or the attached classifier."""
function _replayregressions(cfg::GainLimitReversalBelowRegressionConfig, classifier,
        cols::TSM.TradesColumns, lastix::Integer, regressions)
    @assert all(ix -> cols.pair[ix] == cols.pair[1],1:lastix) "replay guidance requires one pair; first pair=$(cols.pair[1]) rows=$lastix"
    aligned = Dict{Int,NamedTuple{(:price,:gradient),Tuple{Vector{Float32},Vector{Float32}}}}()
    for window in _strategyregressionwindows(cfg)
        if isnothing(regressions)
            featcfg = _rowfeatconfig(cfg.gainlimit, classifier, cols, 1)
            @assert featcfg isa Features.Features006 "replay regression configuration=$(typeof(featcfg)) requires Features006; pair=$(cols.pair[1]) window=$window"
            columns = _regressioncolumns(featcfg, window)
        else
            @assert haskey(regressions, window) "private replay regression window=$window missing; available=$(keys(regressions))"
            table = regressions[window]
            columns = RegressionColumns(table[!, :opentime], table[!, :regry], table[!, :grad])
        end
        aligned[window] = _alignregression(columns, view(cols.opentime, 1:lastix))
    end
    return ReplayRegressionContext(get(aligned, cfg.triggerregrwindow, nothing),
        get(aligned, cfg.trendregrwindow, nothing))
end

"""Apply the same long/short gates in live and replay paths, then manage existing positions.

A gate veto downgrades the open label to its hold label and marks the corresponding
`TRIGGER_GLRBR_*GATEBLOCKED` condition in the `triggered` Trades column."""
function _applyregressiongates!(cfg::GainLimitReversalBelowRegressionConfig, classifier,
        cols::TSM.TradesColumns, ix::Integer, distance, slope)
    if cols.label[ix] in (longopen, longstrongopen)
        distance_triggered = cfg.triggerregrwindow == 0 || (!isnothing(distance) && distance <= -cfg.triggerdist)
        trend_triggered = cfg.trendregrwindow == 0 || (!isnothing(slope) && slope > -cfg.trendgainthreshold)
        if !(distance_triggered && trend_triggered)
            cols.label[ix] = longhold
            marktrigger!(cols, ix, TRIGGER_GLRBR_LONGGATEBLOCKED)
        end
    elseif cols.label[ix] in (shortopen, shortstrongopen)
        distance_triggered = cfg.triggerregrwindow == 0 || (!isnothing(distance) && distance >= cfg.triggerdist)
        trend_triggered = cfg.trendregrwindow == 0 || (!isnothing(slope) && slope < cfg.trendgainthreshold)
        if !(distance_triggered && trend_triggered)
            cols.label[ix] = shorthold
            marktrigger!(cols, ix, TRIGGER_GLRBR_SHORTGATEBLOCKED)
        end
    end
    return gain_limit_reversal!(cfg.gainlimit, classifier, cols, ix)
end

"""Read prealigned replay guidance only for open signals; configuration/coverage was checked at setup."""
function gain_limit_reversal_below_regression!(cfg::GainLimitReversalBelowRegressionConfig,
        context::ReplayRegressionContext, cols::TSM.TradesColumns, ix::Integer)
    @assert cols.score[ix] > 0f0 "preclassified replay score=$(cols.score[ix]) must be positive at ix=$ix"
    distance = slope = nothing
    if cols.label[ix] in (longopen, longstrongopen, shortopen, shortstrongopen)
        distance = isnothing(context.trigger) ? nothing : _regressiondistance(context.trigger.price[ix], cols.close[ix])
        slope = isnothing(context.trend) ? nothing : _regressionslope(context.trend.price[ix], context.trend.gradient[ix])
    end
    return _applyregressiongates!(cfg, nothing, cols, ix, distance, slope)
end

"""
     gain_limit_reversal_below_regression!(cfg, classifier, cols, ix)

Gate open signals using the fitted regression before delegating to
`gain_limit_reversal!`. Mutates Trades row `ix` in place and returns `nothing`.

For a long-open label, the row close must be at least `cfg.triggerdist` below the
regression line over `cfg.triggerregrwindow`, and the regression line's relative gain per
hour over `cfg.trendregrwindow` must be greater than `-cfg.trendgainthreshold`. For a
short-open label, the close must be at least `cfg.triggerdist` above the regression line,
and the regression gain per hour must be less than `cfg.trendgainthreshold`. The
regression-line distance is `(close - regression_price) / regression_price`; the trend
value is returned by `Features.relativegain` and is a relative gain, not a regression-line
price. A zero trigger or trend window disables its corresponding gate.

When a regression endpoint is nonpositive or non-finite (possible for a raw-price linear
fit during an extreme crash), the affected gate cannot be evaluated and is treated as not
triggered, so the open label is downgraded to hold: no new positions are opened while the
regression line is nonsensical, and existing positions remain managed by
`gain_limit_reversal!`.

If an open signal fails either gate, it is downgraded to the matching hold label. The
underlying gain-limit reversal algorithm then performs classification when `score == 0f0`,
carries order and stop-limit state from row `ix-1`, updates close brackets, and applies
the open threshold and reversal ordering rules. Amounts and order status are not changed
here; they are decided afterwards by `_process_advice_row!` (replay) or by `Trade` (live).
"""
function gain_limit_reversal_below_regression!(cfg::GainLimitReversalBelowRegressionConfig, classifier, cols::TSM.TradesColumns, ix::Integer)
    @assert cfg.triggerdist >= 0f0 "triggerdist=$(cfg.triggerdist) must be nonnegative"
    @assert cfg.triggerregrwindow >= 0 "triggerregrwindow=$(cfg.triggerregrwindow) must be nonnegative"
    @assert cfg.trendregrwindow >= 0 "trendregrwindow=$(cfg.trendregrwindow) must be nonnegative"
    @assert cfg.trendgainthreshold >= 0f0 "trendgainthreshold=$(cfg.trendgainthreshold) must be nonnegative"

    if cols.score[ix] == 0f0
        _get_classifier_result!(classifier, cols, ix)
    end
    trigger = trend = nothing
    if cfg.triggerregrwindow > 0 || cfg.trendregrwindow > 0
        featcfg = _rowfeatconfig(cfg.gainlimit, classifier, cols, ix)
        @assert featcfg isa Features.Features006 "regression configuration=$(typeof(featcfg)) unavailable for pair=$(cols.pair[ix]) windows=$(cfg.triggerregrwindow),$(cfg.trendregrwindow)"
        if cfg.triggerregrwindow > 0
            trigger = _regressionvalue(_regressioncolumns(featcfg,cfg.triggerregrwindow),cols.opentime[ix])
        end
        if cfg.trendregrwindow > 0
            trend = cfg.trendregrwindow == cfg.triggerregrwindow ? trigger :
                _regressionvalue(_regressioncolumns(featcfg,cfg.trendregrwindow),cols.opentime[ix])
        end
    end
    distance = slope = nothing
    if cols.label[ix] in (longopen, longstrongopen, shortopen, shortstrongopen)
        isnothing(trigger) || (distance = _regressiondistance(trigger.price, cols.close[ix]))
        isnothing(trend) || (slope = _regressionslope(trend.price, trend.gradient))
    end
    return _applyregressiongates!(cfg, classifier, cols, ix, distance, slope)
end


"""Clear one order lane, and for close lanes its stop-loss bracket leg as well."""
function _resetorder(cols::TSM.TradesColumns, ix::Integer, lane::Symbol; reset_pavg::Bool)
    if lane === :lo
        cols.lo_limit[ix] = 0f0
        cols.lo_amount[ix] = 0f0
        TSM.setcategorical!(cols.lo_status, ix, "closed")
        cols.lol_filled[ix] = 0f0
        TSM.setcategorical!(cols.lo_id, ix, "none")
        reset_pavg && (cols.lol_pavg[ix] = 0f0)
    elseif lane === :lc
        cols.lc_limit[ix] = 0f0
        cols.lc_amount[ix] = 0f0
        TSM.setcategorical!(cols.lc_status, ix, "closed")
        cols.lcl_filled[ix] = 0f0
        TSM.setcategorical!(cols.lc_id, ix, "none")
        # the stop leg only exists as the second leg of the close bracket
        cols.lcsl_limit[ix] = 0f0
        TSM.setcategorical!(cols.lcsl_status, ix, "closed")
        TSM.setcategorical!(cols.lcsl_id, ix, "none")
        reset_pavg && (cols.lcl_pavg[ix] = 0f0)
    elseif lane === :so
        cols.so_limit[ix] = 0f0
        cols.so_amount[ix] = 0f0
        TSM.setcategorical!(cols.so_status, ix, "closed")
        cols.sol_filled[ix] = 0f0
        TSM.setcategorical!(cols.so_id, ix, "none")
        reset_pavg && (cols.sol_pavg[ix] = 0f0)
    elseif lane === :sc
        cols.sc_limit[ix] = 0f0
        cols.sc_amount[ix] = 0f0
        TSM.setcategorical!(cols.sc_status, ix, "closed")
        cols.scl_filled[ix] = 0f0
        TSM.setcategorical!(cols.sc_id, ix, "none")
        cols.scsl_limit[ix] = 0f0
        TSM.setcategorical!(cols.scsl_status, ix, "closed")
        TSM.setcategorical!(cols.scsl_id, ix, "none")
        reset_pavg && (cols.scl_pavg[ix] = 0f0)
    else
        error("unsupported order lane=$(lane)")
    end
    return nothing
end

function _open_hit_spec(cols::TSM.TradesColumns, ix::Integer)
    label = cols.label[ix]
    lo_limit = cols.lo_limit[ix]
    lo_amount = cols.lo_amount[ix]
    so_limit = cols.so_limit[ix]
    so_amount = cols.so_amount[ix]
    high = cols.high[ix]
    low = cols.low[ix]
    long_open_hit = islongopenlabel(label) && (lo_amount > 0f0) && _openlimitactive(lo_limit) && _price_in_bar((lo_limit), low, high, :low)
    short_open_hit = isshortopenlabel(label) && (so_amount > 0f0) && _openlimitactive(so_limit) && _price_in_bar((so_limit), low, high, :high)
    @assert !(long_open_hit && short_open_hit) "Both long and short open limits matched same bar at ix=$(ix): lo=$(lo_limit), so=$(so_limit), low=$(low), high=$(high)"
    if long_open_hit
        return (side=:long, limitprice=lo_limit, amount=lo_amount)
    elseif short_open_hit
        return (side=:short, limitprice=so_limit, amount=so_amount)
    end
    return nothing
end

function _apply_open_hit!(cfg::GainLimitReversalConfig, cols::TSM.TradesColumns, ix::Integer, side::Symbol, limitprice::Float32, amount::Float32)
    closeprice = cols.close[ix]
    if side == :long
        @assert cols.sp_amount[ix] == 0f0 "Long open hit at ix=$(ix) but sp_amount=$(cols.sp_amount[ix]) is not zero"
        prior_amount = cols.lp_amount[ix]
        prior_pavg = cols.lol_pavg[ix]
        total_amount = prior_amount + amount
        entryprice = (prior_amount > 0f0) && (prior_pavg > 0f0) ? ((prior_amount * prior_pavg + amount * limitprice) / total_amount) : limitprice
        ismissing(cols.lastopentrade[ix]) && (cols.lastopentrade[ix] = cols.opentime[ix])
        cols.lp_amount[ix] = total_amount
        cols.lol_pavg[ix] = entryprice
        _resetorder(cols, ix, :lo, reset_pavg=false)
        cols.lc_amount[ix] = cols.lp_amount[ix]
        cols.lcl_filled[ix] = 0f0
        TSM.setcategorical!(cols.lc_status, ix, "submitted")
        # lc_limit may still carry a stale value from a previously closed position; anchor the
        # bracket at the last close price now that the fill is known.
        _setclosebracket!(cfg, cols, ix, longclose, closeprice, _open_close_limit(cfg, closeprice, up, 0f0))
    elseif side == :short
        @assert cols.lp_amount[ix] == 0f0 "Short open hit at ix=$(ix) but lp_amount=$(cols.lp_amount[ix]) is not zero"
        prior_amount = cols.sp_amount[ix]
        prior_pavg = cols.sol_pavg[ix]
        total_amount = prior_amount + amount
        entryprice = (prior_amount > 0f0) && (prior_pavg > 0f0) ? ((prior_amount * prior_pavg + amount * limitprice) / total_amount) : limitprice
        ismissing(cols.lastopentrade[ix]) && (cols.lastopentrade[ix] = cols.opentime[ix])
        cols.sp_amount[ix] = total_amount
        cols.sol_pavg[ix] = entryprice
        _resetorder(cols, ix, :so, reset_pavg=false)
        cols.sc_amount[ix] = cols.sp_amount[ix]
        cols.scl_filled[ix] = 0f0
        TSM.setcategorical!(cols.sc_status, ix, "submitted")
        _setclosebracket!(cfg, cols, ix, shortclose, closeprice, _open_close_limit(cfg, closeprice, down, 0f0))
    else
        error("unsupported open hit side=$(side)")
    end
    return nothing
end

function _apply_open_hit!(cfg::GainLimitReversalBelowRegressionConfig, cols::TSM.TradesColumns, ix::Integer, side::Symbol, limitprice::Float32, amount::Float32)
    return _apply_open_hit!(cfg.gainlimit, cols, ix, side, limitprice, amount)
end

"""Carry the resting order and position state of row `ix-1` into row `ix`.

Only order/position state is carried. `opentime`, `high`, `low`, `close`, `score` and
`label` are prepopulated per row by the replay input and must never be overwritten here."""
function _rowtakeover!(cols::TSM.TradesColumns, ix::Integer)
    ix > 1 || return nothing
    prev = ix - 1
    @inbounds begin
        cols.lo_limit[ix] = cols.lo_limit[prev]
        cols.lc_limit[ix] = cols.lc_limit[prev]
        cols.so_limit[ix] = cols.so_limit[prev]
        cols.sc_limit[ix] = cols.sc_limit[prev]
        cols.lcsl_limit[ix] = cols.lcsl_limit[prev]
        cols.scsl_limit[ix] = cols.scsl_limit[prev]
        cols.lo_amount[ix] = cols.lo_amount[prev]
        cols.lc_amount[ix] = cols.lc_amount[prev]
        cols.so_amount[ix] = cols.so_amount[prev]
        cols.sc_amount[ix] = cols.sc_amount[prev]
        cols.lo_status[ix] = cols.lo_status[prev]
        cols.lc_status[ix] = cols.lc_status[prev]
        cols.so_status[ix] = cols.so_status[prev]
        cols.sc_status[ix] = cols.sc_status[prev]
        cols.lol_filled[ix] = cols.lol_filled[prev]
        cols.lcl_filled[ix] = cols.lcl_filled[prev]
        cols.sol_filled[ix] = cols.sol_filled[prev]
        cols.scl_filled[ix] = cols.scl_filled[prev]
        cols.lo_id[ix] = cols.lo_id[prev]
        cols.lc_id[ix] = cols.lc_id[prev]
        cols.so_id[ix] = cols.so_id[prev]
        cols.sc_id[ix] = cols.sc_id[prev]
        cols.lol_pavg[ix] = cols.lol_pavg[prev]
        cols.lcl_pavg[ix] = cols.lcl_pavg[prev]
        cols.sol_pavg[ix] = cols.sol_pavg[prev]
        cols.scl_pavg[ix] = cols.scl_pavg[prev]
        cols.lastopentrade[ix] = cols.lastopentrade[prev]
        cols.lp_amount[ix] = cols.lp_amount[prev]
        cols.sp_amount[ix] = cols.sp_amount[prev]
    end
    return nothing
end

"""Execute per-sample strategy updates and gain materialization outside the algorithm implementation.

Optional `regressions` supplies private tables keyed by window with exact `opentime`,
`regry` and `grad` columns. Otherwise guidance is resolved from the attached classifier.
Regression configuration and coverage are validated before entering the row loop.
"""
function simulate_gains!(cfg::StrategyConfig, tp::TsTp, lastix::Integer, gaindf::DataFrame=emptygaindf(); regressions::Union{Nothing,AbstractDict}=nothing)
    lastix <= 0 && return tp
    @assert !isnothing(gaindf) "expeting gaindf to be a DataFrame when gain materialization is requested"

    # Resolved once: the replay frame is prepopulated, so no column is added or replaced
    # while the loop runs and the handles stay valid throughout.
    cols = TSM.TradesColumns(tp.tradesdf)
    # Function barrier: `StrategyConfig.algorithm` is typed `Function`, so calling it per row
    # would dispatch dynamically and box every argument - 544 bytes per row for `cols` alone.
    classifier = cfg.algorithm === gain_limit_reversal_below_regression! ?
        _replayregressions(cfg.algorithmconfig, cfg.classifier, cols, lastix, regressions) : cfg.classifier
    _simulate_gains_rows!(cfg.algorithm, cfg.algorithmconfig, classifier, cfg, tp, cols, lastix, gaindf)

    tp.last_update_dt = cols.opentime[lastix]
    return tp
end

"""Run the replay row loop with `algorithm` resolved to a concrete type."""
function _simulate_gains_rows!(algorithm::F, algorithmconfig::AbstractAlgorithmConfig, classifier, cfg::StrategyConfig, tp::TsTp, cols::TSM.TradesColumns, lastix::Integer, gaindf::DataFrame) where {F}
    last_openix = 0
    pending_open = nothing
    for ix in 1:lastix
        try
            _rowtakeover!(cols, ix)
            last_openix = _materialize_gains_sample_from_trades!(gaindf, cols, ix, last_openix; makerfee=cfg.makerfee)
            if !isnothing(pending_open)
                # Replay row `ix` is the first decision row that can observe the
                # prior row's candle hit. Close materialization must run first so
                # same-row flip cases can flatten the old side before opening the
                # new side.
                pending_side, pending_limitprice, pending_amount = pending_open
                can_apply = pending_side == :long ? (cols.sp_amount[ix] == 0f0) : (cols.lp_amount[ix] == 0f0)
                if can_apply
                    _apply_open_hit!(algorithmconfig, cols, ix, pending_side, pending_limitprice, pending_amount)
                    last_openix = ix
                end
                pending_open = nothing
            end
            # algorithm after materialization because label and order limits are set on the basis of the last minute (ix is the last complete minute sample in the past) and prices can hit these limits from the next ix+1 minute
            algorithm(algorithmconfig, classifier, cols, ix)
            _process_advice_row!(cfg, cols, ix)
            _validate_row_consistency(cols, ix)
            # Any open hit detected on row `ix` is only actionable from row
            # `ix+1`, matching the replay convention that row `ix` just made the
            # candle visible and decided whether the limit matched.
            openhit = _open_hit_spec(cols, ix)
            if !isnothing(openhit)
                pending_open = openhit
            end
        catch err
            if err isa AssertionError
                lo = max(1, ix - 1)
                println(stderr, "Assertion in simulate_gains! at ix=$(ix). Last tradesdf rows $(lo):$(ix):")
                show(stderr, MIME("text/plain"), tp.tradesdf[lo:ix, :]; allrows=true, allcols=true)
                println(stderr)
            end
            rethrow(err)
        end
    end
    return nothing
end

"""Return the base amount a lane may still open, sized by budget and available equity.

Two independent caps, both read from row `ix` so no ledger is needed: the lane's own open
position consumes `maxbudgetquote`, and `freequote` limits what the account can actually
fund. `limitprice` converts the resulting quote amount into a base amount."""
@inline function _laneopenamount(strategy::StrategyConfig, invested_amount::Float32, invested_pavg::Float32, limitprice::Float32, freequote::Float32)::Float32
    limitprice > 0f0 || return 0f0
    remaining = strategy.maxbudgetquote - invested_amount * invested_pavg
    available = min(remaining, freequote)
    available >= strategy.minorderquote || return 0f0
    return available / limitprice
end

"Input is :label, :score, :lo_limit, :lc_limit, :so_limit, :sc_limit. Output is :lo_status, :so_status, :lo_amount, :so_amount."
function _process_advice_row!(strategy::StrategyConfig, cols::TSM.TradesColumns, ix::Integer)
    freequote = cols.freequote[ix]
    if islongopenlabel(cols.label[ix]) && (cols.sp_amount[ix] == 0f0)
        cols.so_amount[ix] = 0f0
        lo_limit = cols.lo_limit[ix]
        amount = _laneopenamount(strategy, cols.lp_amount[ix], cols.lol_pavg[ix], lo_limit > 0f0 ? lo_limit : cols.close[ix], freequote)
        TSM.setcategorical!(cols.lo_status, ix, "submitted")
        cols.lo_amount[ix] = amount
        if cols.lp_amount[ix] == 0f0
            cols.lol_pavg[ix] = 0f0
        end
        cols.lol_filled[ix] = 0f0
    end
    if isshortopenlabel(cols.label[ix]) && (cols.lp_amount[ix] == 0f0)
        cols.lo_amount[ix] = 0f0
        so_limit = cols.so_limit[ix]
        amount = _laneopenamount(strategy, cols.sp_amount[ix], cols.sol_pavg[ix], so_limit > 0f0 ? so_limit : cols.close[ix], freequote)
        TSM.setcategorical!(cols.so_status, ix, "submitted")
        cols.so_amount[ix] = amount
        if cols.sp_amount[ix] == 0f0
            cols.sol_pavg[ix] = 0f0
        end
        cols.sol_filled[ix] = 0f0
    end
end

function _validate_row_consistency(cols::TSM.TradesColumns, ix::Integer)::Nothing
    @assert !((cols.lp_amount[ix] > 0f0) && (cols.sp_amount[ix] > 0f0)) "Invalid overlap at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), sp_amount=$(cols.sp_amount[ix]). A row cannot hold long and short position amounts at the same time."

    coupled_short_reversal = (cols.lp_amount[ix] > 0f0) && (cols.so_amount[ix] > 0f0)
    if coupled_short_reversal
        lc_limit = cols.lc_limit[ix]
        so_limit = cols.so_limit[ix]
        @assert ((lc_limit == 0f0) && (so_limit == 0f0)) || ((lc_limit > 0f0) && (so_limit > 0f0) && (lc_limit <= so_limit)) "Expected long-close limit to match no later than short-open limit at ix=$(ix): lc_limit=$(lc_limit), so_limit=$(so_limit), lp_amount=$(cols.lp_amount[ix]), so_amount=$(cols.so_amount[ix])"
    end

    coupled_long_reversal = (cols.sp_amount[ix] > 0f0) && (cols.lo_amount[ix] > 0f0)
    if coupled_long_reversal
        sc_limit = cols.sc_limit[ix]
        lo_limit = cols.lo_limit[ix]
        @assert ((sc_limit == 0f0) && (lo_limit == 0f0)) || ((sc_limit > 0f0) && (lo_limit > 0f0) && (sc_limit >= lo_limit)) "Expected short-close limit to match no later than long-open limit at ix=$(ix): sc_limit=$(sc_limit), lo_limit=$(lo_limit), sp_amount=$(cols.sp_amount[ix]), lo_amount=$(cols.lo_amount[ix])"
    end

    if islongopenlabel(cols.label[ix])
        @assert _hasguidance(cols.lo_limit[ix], cols.lc_limit[ix]) "Missing long guidance for long open signal at ix=$(ix): lo=$(cols.lo_limit[ix]), lc=$(cols.lc_limit[ix])"
        @assert cols.so_limit[ix] == 0f0 "Expected zero so_limit for long open orders at ix=$(ix):, so_limit=$(cols.so_limit[ix])"
    end
    if isshortopenlabel(cols.label[ix])
        @assert _hasguidance(cols.so_limit[ix], cols.sc_limit[ix]) "Missing short guidance for short open signal at ix=$(ix): so=$(cols.so_limit[ix]), sc=$(cols.sc_limit[ix])"
        @assert cols.lo_limit[ix] == 0f0 "Expected zero lo_limit for short open orders at ix=$(ix):, lo_limit=$(cols.lo_limit[ix])"
    end
    @assert (ismissing(cols.lastopentrade[ix]) || (cols.opentime[1] <= cols.lastopentrade[ix] <= cols.opentime[ix])) "$(cols.opentime[1]) <= lastopentrade[ix=$ix]=$(cols.lastopentrade[ix]) <= $(cols.opentime[ix])"
    if (cols.lp_amount[ix] > 0f0)
        @assert cols.sp_amount[ix] == 0f0 "Expected zero sp_amount for long positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), sp_amount=$(cols.sp_amount[ix])"
        @assert cols.lol_pavg[ix] > 0f0 "Expected positive lo_pavg for long positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), lo_pavg=$(cols.lol_pavg[ix])"
        @assert cols.lc_limit[ix] > 0f0 "Expected positive lc_limit for long positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), lc_limit=$(cols.lc_limit[ix])"
        @assert !ismissing(cols.lastopentrade[ix]) "Expected non-missing lastopentrade for long positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), lastopentrade=$(cols.lastopentrade[ix])"
    elseif (cols.sp_amount[ix] > 0f0)
        @assert cols.lp_amount[ix] == 0f0 "Expected zero lp_amount for short positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix]), sp_amount=$(cols.sp_amount[ix])"
        @assert cols.sol_pavg[ix] > 0f0 "Expected positive so_pavg for short positions at ix=$(ix): sp_amount=$(cols.sp_amount[ix]), so_pavg=$(cols.sol_pavg[ix])"
        @assert cols.sc_limit[ix] > 0f0 "Expected positive sc_limit for short positions at ix=$(ix): sp_amount=$(cols.sp_amount[ix]), sc_limit=$(cols.sc_limit[ix])"
        @assert !ismissing(cols.lastopentrade[ix]) "Expected non-missing lastopentrade for short positions at ix=$(ix): sp_amount=$(cols.sp_amount[ix]), lastopentrade=$(cols.lastopentrade[ix])"
    else
        @assert cols.lp_amount[ix] == 0f0 "Expected zero lp_amount for flat positions at ix=$(ix): lp_amount=$(cols.lp_amount[ix])"
        @assert cols.sp_amount[ix] == 0f0 "Expected zero sp_amount for flat positions at ix=$(ix): sp_amount=$(cols.sp_amount[ix])"
        @assert cols.sol_pavg[ix] == 0f0 "Expected zero so_pavg for flat positions at ix=$(ix): so_pavg=$(cols.sol_pavg[ix])"
        @assert cols.lol_pavg[ix] == 0f0 "Expected zero lo_pavg for flat positions at ix=$(ix): lo_pavg=$(cols.lol_pavg[ix])"
        @assert ismissing(cols.lastopentrade[ix]) "Expected missing lastopentrade for flat positions at ix=$(ix): lastopentrade=$(cols.lastopentrade[ix])"
    end
    return nothing
end

function _materialize_gains_sample_from_trades!(result::Union{Nothing, DataFrame}, cols::TSM.TradesColumns, ix::Integer, last_openix::Int; makerfee::Float32=0f0)::Int

    if cols.lp_amount[ix] > 0f0
        openprice = cols.lol_pavg[ix]
        @assert openprice > 0f0 "Expected positive long openprice at ix=$(ix): openprice=$(openprice), last_openix=$(last_openix), lo_pavg=$(cols.lol_pavg[ix]), lo_limit[last_openix]=$(last_openix > 0 ? cols.lo_limit[last_openix] : missing)"
        minutes = Int(div(Dates.value(cols.opentime[ix] - cols.lastopentrade[ix]), 60000)) + 1
        stoplimit = cols.lcsl_limit[ix]
        # stop before take profit: a bar covering both legs cannot tell which executed first, so the adverse leg wins
        if (stoplimit > 0f0) && _price_in_bar(stoplimit, cols.low[ix], cols.high[ix], :low)
            TSM.setcategorical!(cols.closereason, ix, "stoploss")
            gain = (stoplimit - openprice) / openprice
            push!(result, (up, (ix - last_openix + 1), minutes, gain, (gain - 2f0 * makerfee), cols.lastopentrade[ix], cols.opentime[ix], last_openix, ix))
            cols.lcl_pavg[ix] = stoplimit
            _resetorder(cols, ix, :lc, reset_pavg=false)
            last_openix = 0
        elseif _price_in_bar(cols.lc_limit[ix], cols.low[ix], cols.high[ix], :high)
            TSM.setcategorical!(cols.closereason, ix, "takeprofit")
            gain = (cols.lc_limit[ix] - openprice) / openprice
            push!(result, (up, (ix - last_openix + 1), minutes, gain, (gain - 2f0 * makerfee), cols.lastopentrade[ix], cols.opentime[ix], last_openix, ix))
            cols.lcl_pavg[ix] = cols.lc_limit[ix]
            _resetorder(cols, ix, :lc, reset_pavg=false)
            last_openix = 0
        end
    elseif cols.sp_amount[ix] > 0f0
        openprice = cols.sol_pavg[ix]
        @assert openprice > 0f0 "Expected positive short openprice at ix=$(ix): openprice=$(openprice), last_openix=$(last_openix), so_pavg=$(cols.sol_pavg[ix]), so_limit[last_openix]=$(last_openix > 0 ? cols.so_limit[last_openix] : missing)"
        minutes = Int(div(Dates.value(cols.opentime[ix] - cols.lastopentrade[ix]), 60000)) + 1
        stoplimit = cols.scsl_limit[ix]
        if (stoplimit > 0f0) && _price_in_bar(stoplimit, cols.low[ix], cols.high[ix], :high)
            TSM.setcategorical!(cols.closereason, ix, "stoploss")
            gain = -(stoplimit - openprice) / openprice
            push!(result, (down, (ix - last_openix + 1), minutes, gain, (gain - 2f0 * makerfee), cols.lastopentrade[ix], cols.opentime[ix], last_openix, ix))
            cols.scl_pavg[ix] = stoplimit
            _resetorder(cols, ix, :sc, reset_pavg=false)
            last_openix = 0
        elseif _price_in_bar(cols.sc_limit[ix], cols.low[ix], cols.high[ix], :low)
            TSM.setcategorical!(cols.closereason, ix, "takeprofit")
            gain = -(cols.sc_limit[ix] - openprice) / openprice
            push!(result, (down, (ix - last_openix + 1), minutes, gain, (gain - 2f0 * makerfee), cols.lastopentrade[ix], cols.opentime[ix], last_openix, ix))
            cols.scl_pavg[ix] = cols.sc_limit[ix]
            _resetorder(cols, ix, :sc, reset_pavg=false)
            last_openix = 0
        end
    end
    if last_openix == 0
        cols.lastopentrade[ix] = missing
        cols.lp_amount[ix] = 0f0
        cols.sp_amount[ix] = 0f0
        cols.lol_pavg[ix] = 0f0
        cols.sol_pavg[ix] = 0f0
    end

    return last_openix
end

"""Prepare one replay pair-scoped Trades DataFrame from prediction inputs.

- Receives a resultview DataFrame with columns: target, opentime, high, low, close, pivot, coin, rangeid, set, score, label
- Adds via TSM.settrades! all Trades columns: opentime, pair, lo_id/lc_id/so_id/sc_id, lo_status/lc_status/so_status/sc_status, etc.
- Stores optional metadata columns from the metadata dict.
"""
function preparereplaytrades!(ts::TsCache, xc::Xch.XchCache, base::AbstractString, resultsdf::AbstractDataFrame, scores::AbstractVector, labels::AbstractVector;
    quotecoin::AbstractString=EnvConfig.pairquote,
    metadata::AbstractDict{Symbol, Any}=Dict{Symbol, Any}(),
    datetime::Union{Nothing, DateTime}=nothing,
)::TsTp
    n = size(resultsdf, 1)
    @assert n == length(scores) == length(labels) "size(resultsdf, 1)=$(n) must match scores=$(length(scores)) and labels=$(length(labels))"
    @assert :opentime in propertynames(resultsdf) "resultsdf must contain :opentime; names=$(names(resultsdf))"
    @assert :close in propertynames(resultsdf) "resultsdf must contain :close; names=$(names(resultsdf))"

    pair = tspairkey(base, quotecoin)
    tp = getpairstate!(ts, pair)

    rebuild = true
    if nrow(tp.tradesdf) == n && (:opentime in propertynames(tp.tradesdf))
        if n == 0
            rebuild = false
        else
            rebuild = (tp.tradesdf[1, :opentime] != resultsdf[1, :opentime]) || (tp.tradesdf[n, :opentime] != resultsdf[n, :opentime])
        end
    end

    if rebuild
        # Must copy: `resultsdf` is a group view of the shared results table, and the replay
        # writes :score/:label per row - aliasing it would mutate the predictions.
        tradesdf = DataFrame(resultsdf)
        ohlcv_cols = filter(col -> col in propertynames(tradesdf), [:open, :basevolume, :pivot, :coin, :target])
        !isempty(ohlcv_cols) && select!(tradesdf, Not(ohlcv_cols))
        TSM.settrades!(xc.tsm, base, quotecoin, tradesdf)
        tp = syncpairtrades!(ts, xc, base, quotecoin; datetime=datetime)
    else
        tp = syncpairtrades!(ts, xc, base, quotecoin; datetime=datetime)
        tp.tradesdf[!, :close] .= resultsdf[!, :close]
        tp.tradesdf[!, :high] .= resultsdf[!, :high]
        tp.tradesdf[!, :low] .= resultsdf[!, :low]
    end

    if n > 0
        fill!(@view(tp.tradesdf[:, :lo_limit]), 0f0)
        fill!(@view(tp.tradesdf[:, :lc_limit]), 0f0)
        fill!(@view(tp.tradesdf[:, :so_limit]), 0f0)
        fill!(@view(tp.tradesdf[:, :sc_limit]), 0f0)
    end

    for ix in 1:n
        TSM.settrades_score!(tp.tradesdf, ix, scores[ix])
        TSM.settrades_label!(tp.tradesdf, ix, labels[ix])
    end

    for (k, v) in metadata
        for ix in 1:n
            TSM.settradesfield!(tp.tradesdf, ix, Symbol(k), v)
        end
    end
    return tp
end

function _validatereplayprepared!(tp::TsTp, lastix::Integer)::Nothing
    @assert !isempty(tp.pair) "Replay pair identifier must be non-empty"

    required_cols = (
        :opentime,
        :label,
        :score,
        :lastopentrade,
        :close,
        :high,
        :low,
        :lo_limit,
        :lc_limit,
        :so_limit,
        :sc_limit,
    )
    missing_cols = Symbol[col for col in required_cols if !(col in propertynames(tp.tradesdf))]
    @assert isempty(missing_cols) "Replay state for pair=$(tp.pair) is not prepared; missing columns=$(missing_cols)"

    if lastix > 0
        @assert nrow(tp.tradesdf) >= lastix "Replay state for pair=$(tp.pair) has fewer rows=$(nrow(tp.tradesdf)) than lastix=$(lastix)"
        if :pair in propertynames(tp.tradesdf)
            rowpair = uppercase(String(tp.tradesdf[1, :pair]))
            @assert rowpair == uppercase(tp.pair) "Replay state pair mismatch for pair=$(tp.pair): tradesdf pair=$(rowpair)"
        end
        # 0f0 is the live-path "not yet classified" sentinel; replay rows are prepopulated
        # with classifier output, so it must never appear here.
        scores = tp.tradesdf[!, :score]
        badix = findfirst(ix -> !(scores[ix] > 0f0), 1:lastix)
        @assert isnothing(badix) "Replay score must be positive for pair=$(tp.pair); got score=$(isnothing(badix) ? "" : scores[badix]) at ix=$(badix)"
    end
    return nothing
end

"""Process gains for one replay pair after its Trades DataFrame has been prepared explicitly.

The strategy configuration is used for the replay algorithm and execution sizing.
A gain segment still open at lastix is dropped, matching `TSM.compilegains` with `setpartitions=true`.
Optional `regressions` supplies private, timestamp-aligned regression tables keyed by window,
avoiding classifier feature initialization for preclassified replay inputs.
"""
function processreplaygains!(tp::TsTp;
    strategy::StrategyConfig,
    lastix::Integer=nrow(tp.tradesdf),
    regressions::Union{Nothing,AbstractDict}=nothing,
)::DataFrame
    _validatereplayprepared!(tp, lastix)
    gaindf = emptygaindf()

    if lastix > 0
        try
            simulate_gains!(strategy, tp, lastix, gaindf; regressions)
        catch err
            if (err isa MethodError) && (getfield(err, :f) === strategy.algorithm)
                throw(ArgumentError("strategy algorithm $(strategy.algorithm) does not support required signature in replay gain processing. Expected call shape: algorithm(algorithmconfig, classifier, cols::TSM.TradesColumns, ix::Integer)."))
            end
            rethrow(err)
        end
    end

    return gaindf
end

include("tradingstrategyconfig.jl")
include("artifactpipeline.jl")
include("RegimeCalendar.jl")
include("RegimePipeline.jl")

end # module
