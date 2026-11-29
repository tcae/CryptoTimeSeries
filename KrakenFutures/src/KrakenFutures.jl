module KrakenFutures

using Base64, DataFrames, Dates, Downloads, EnvConfig, HTTP, JSON, Logging, SHA
	using XchAdapter
	import XchAdapter: rawcache, exchangeid, symbolinfo, validsymbol, getklines, get24h, balances, positionsnapshot, accountsnapshot, emptyorders, openorders, order, cancelorder, createorder, amendorder, servertime, symboltoken, executionorderspec, marginlimits, marginpermitted, marketdataheartbeats, marketdataheartbeat, wsorderssnapshot, wsordersheartbeat, wsbalancessnapshot, wsbalancesheartbeat, ws_orders, ws_balances, accountcapacity, closeorder, upsertcloseorder!, upsertopenorder!, directsequence!, wsclosedkline
import XchAdapter: normalize_order_status

# Use HTTP.jl 1.x built-in WebSockets (compatible with Julia 1.11+ Memory-backed buffers).
# The standalone WebSockets.jl 1.x cannot convert SubArray{UInt8,1,Memory{UInt8},...}
# to SubArray{UInt8,1,Vector{UInt8},...} which was confirmed as root cause by Kraken support.
const WebSockets = HTTP.WebSockets

# Rate-limit and diagnostics state (mirroring KrakenSpot)
const _private_rl_lock = ReentrantLock()
const _private_rl_cooldown_until = Ref{Union{Nothing, DateTime}}(nothing)
const _private_call_counter_lock = ReentrantLock()
const _private_call_counter = Dict{String, Int}()
const PRIVATE_READ_COOLDOWN = Dates.Second(45)
const SERVERTIME_RETRY_SECONDS = 60

const EXECUTION_CONFIG_PATH = joinpath(@__DIR__, "..", "data", "execution_config.json")

"Load the Kraken Futures execution configuration for side-specific order limits and instruments."
function executionconfig()
	isfile(EXECUTION_CONFIG_PATH) || error("missing KrakenFutures execution config: $(EXECUTION_CONFIG_PATH)")
	return JSON.parsefile(EXECUTION_CONFIG_PATH; dicttype=Dict{String, Any})
end

function _executionconfigside(configside::Union{Nothing, Symbol}, orderside::AbstractString)::Symbol
	if isnothing(configside)
		return lowercase(String(orderside)) == "buy" ? :long : :short
	end
	side = Symbol(lowercase(String(configside)))
	@assert side in (:long, :short) "invalid KrakenFutures configside=$(configside)"
	return side
end

function _executionorderspec(configside::Union{Nothing, Symbol}, orderside::AbstractString)
	side = _executionconfigside(configside, orderside)
	cfg = executionconfig()
	orders = cfg["orders"]
	sidecfg = orders[String(side)]
	instrument = lowercase(String(sidecfg["instrument"]))
	max_quote = haskey(sidecfg, "max_quote") ? (sidecfg["max_quote"]) : nothing
	leverage = haskey(sidecfg, "leverage") ? Int(sidecfg["leverage"]) : 0
	return (side=side, instrument=instrument, max_quote=max_quote, leverage=leverage)
end

"Return side-specific execution config owned by the KrakenFutures adapter."
function _executionorderspec(side::Symbol)
	side in (:long, :short) || error("KrakenFutures executionorderspec side=$(side) must be :long or :short")
	cfg = executionconfig()
	haskey(cfg, "orders") || error("missing KrakenFutures execution config orders section")
	orders = cfg["orders"]
	haskey(orders, String(side)) || error("missing KrakenFutures execution config orders.$(side) section")
	sidecfg = orders[String(side)]
	instrument = haskey(sidecfg, "instrument") ? lowercase(String(sidecfg["instrument"])) : ""
	leverage = haskey(sidecfg, "leverage") ? Int(sidecfg["leverage"]) : 0
	max_quote = haskey(sidecfg, "max_quote") ? (sidecfg["max_quote"]) : nothing
	return (side=side, instrument=instrument, leverage=leverage, max_quote=max_quote)
end

const ROBOT_ORDER_PREFIX = "ROBO-"
const _order_counter_lock = ReentrantLock()
const _order_counter = Ref{Int}(0)
# Lazily initialized on first order placement (runtime, not precompile time) so that
# cliOrdId values are unique across process restarts even when loaded from .ji cache.
# Uses a process/time-derived token so IDs are independent from global RNG state.
const _order_session_token = Ref{String}("")

const _openorders_cache_lock = ReentrantLock()
const _openorders_cache = Ref{Union{Nothing, DataFrame}}(nothing)
const _openorders_cache_time = Ref{Union{Nothing, DateTime}}(nothing)
const OPENORDERS_CACHE_TTL = Dates.Second(30)
const OPENORDERS_CACHE_MAX_STALE = Dates.Hour(2)

"""
Log and reset a private endpoint call-rate summary for the current aggregation window.
Used by shutdown handlers to emit one final diagnostics snapshot.
"""
function log_private_call_summary!()
	lock(_private_call_counter_lock) do
		counts = collect(values(_private_call_counter))
		total_calls = sum(counts)
		endpoint_count = length(counts)
		max_calls = endpoint_count == 0 ? 0 : maximum(counts)
		avg_calls = endpoint_count == 0 ? 0.0 : (total_calls / endpoint_count)
		@info "[KrakenFutures private call rate summary]" total_calls_per_min=total_calls max_calls_per_endpoint_per_min=max_calls avg_calls_per_endpoint_per_min=round(avg_calls; digits=2) endpoints_tracked=endpoint_count
		empty!(_private_call_counter)
	end
	return nothing
end

function _isreadonlyprivateendpoint_futures(endPoint::AbstractString)::Bool
	# Only GET endpoints for account/balance/openorders are considered read-only for cooldown
	return endPoint in [
		"/accounts",
		"/openorders",
		"/fills",
		"/openpositions",
		"/orders/status",
		"/historicalorders",
		"/historicaltriggers",
		"/historicalexecutions",
		"/accountlogcsv",
		"/accountlog",
	]
end

function _omitnonceforreadonlyenabled()::Bool
	raw = lowercase(strip(get(ENV, "KRAKEN_FUTURES_OMIT_NONCE_READS", "true")))
	return raw in ("1", "true", "yes", "on")
end

"Return true when POST requests should include nonce in request body in addition to header."
function _includenonceinpostenabled()::Bool
	raw = lowercase(strip(get(ENV, "KRAKEN_FUTURES_INCLUDE_NONCE_IN_POST_BODY", "")))
	return raw in ("1", "true", "yes", "on")
end

"Legacy no-op: adaptive POST-body nonce fallback is disabled."
function _enablenonceinpostfallback!()
	return false
end

"""
verbosity =
- 0: suppress all output if not an error
- 1: log warnings
- 2: load and save messages are reported
- 3: print debug info
"""
verbosity = 1

const KRAKEN_FUTURES_APIREST = "https://futures.kraken.com/derivatives/api/v3"
const KRAKEN_CHARTS_APIREST = "https://futures.kraken.com/api/charts/v1"
const KRAKEN_FUTURES_WS_PUBLIC = "wss://futures.kraken.com/ws/v1"
const KRAKEN_FUTURES_WS_PRIVATE = "wss://futures.kraken.com/ws/v1"
const _marketdata_ws_last_update_dt = Ref{Union{Nothing, DateTime}}(nothing)
const _marketdata_ws_symbol_lock = ReentrantLock()
const _marketdata_ws_last_update_by_symbol = Dict{String, DateTime}()
const _ws_kline_state_lock = ReentrantLock()
const _ws_last_kline_by_key = Dict{Tuple{String, String}, NamedTuple{(:opentime, :open, :high, :low, :close, :basevolume), Tuple{DateTime, Float32, Float32, Float32, Float32, Float32}}}()
const _ws_closed_kline_by_key = Dict{Tuple{String, String}, NamedTuple{(:opentime, :open, :high, :low, :close, :basevolume), Tuple{DateTime, Float32, Float32, Float32, Float32, Float32}}}()
const _ws_orders_state_lock = ReentrantLock()
const _ws_orders_snapshot = Ref{DataFrame}(DataFrame())
const _ws_orders_last_update_dt = Ref{Union{Nothing, DateTime}}(nothing)
const _ws_balances_state_lock = ReentrantLock()
const _ws_balances_snapshot = Ref{DataFrame}(DataFrame())
const _ws_balances_last_update_dt = Ref{Union{Nothing, DateTime}}(nothing)
const _ws_private_stream_lock = ReentrantLock()
const _ws_private_worker_running = Ref(false)
const _ws_private_orders_channel = Ref{Union{Nothing, Channel{Dict}}}(nothing)
const _ws_private_balances_channel = Ref{Union{Nothing, Channel{Dict}}}(nothing)
const _ws_private_subscribe_ack_timeout = Dates.Second(20)
const _ws_private_min_reconnect_interval = Dates.Second(2)
const _ws_private_backoff_base_seconds = 2.0
const _ws_private_backoff_cap_seconds = 60.0
const _ws_private_backoff_jitter_seconds = 0.75
const _iceberg_sequence_lock = ReentrantLock()
const _iceberg_sequences = Dict{String, Dict{Symbol, Any}}()

const KRAKEN_SPOT_APIREST = "https://api.kraken.com"

const _interval2minutes = Dict(
	"1m" => 1,
	"5m" => 5,
	"15m" => 15,
	"30m" => 30,
	"1h" => 60,
	"4h" => 240,
	"1d" => 1440,
)

const _known_quotes = ["USDT", "USD", "USDC", "EUR", "BTC", "ETH"]
const _nonce_lock = ReentrantLock()
const _last_nonce = Ref{Int}(0)
const _nonce_floor_poison_factor = 20
const _nonce_ms_min_increment = 1
const _nonce_ns_min_increment = 1_000_000_000  # 1 s in ns mode
const _nonce_ns_switch_threshold = 1_000_000_000_000_000
const _nonce_floor_max_future_ms = 86_400_000
const _nonce_floor_max_future_ns = 86_400_000_000_000

"Store one websocket marketdata heartbeat timestamp for KrakenFutures adapter state."
function setmarketdataheartbeat!(dt::DateTime)
	_marketdata_ws_last_update_dt[] = dt
	return dt
end

"Store one websocket marketdata heartbeat timestamp using a cache handle for convenience."
function setmarketdataheartbeat!(bc, dt::DateTime)
	_ = bc
	return setmarketdataheartbeat!(dt)
end

"Store websocket marketdata heartbeat timestamp for one normalized symbol."
function setmarketdataheartbeat!(symbol::AbstractString, dt::DateTime)
	key = uppercase(String(symbol))
	lock(_marketdata_ws_symbol_lock) do
		_marketdata_ws_last_update_by_symbol[key] = dt
	end
	setmarketdataheartbeat!(dt)
	return dt
end

"Store websocket marketdata heartbeat timestamp for one symbol using a cache handle."
function setmarketdataheartbeat!(bc, symbol::AbstractString, dt::DateTime)
	_ = bc
	return setmarketdataheartbeat!(symbol, dt)
end

_klinekey(symbol::AbstractString, interval::AbstractString) = (uppercase(String(symbol)), String(interval))

function _recordwskline!(symbol::AbstractString, interval::AbstractString, candle)
	key = _klinekey(symbol, interval)
	lock(_ws_kline_state_lock) do
		prev = get(_ws_last_kline_by_key, key, nothing)
		if isnothing(prev)
			_ws_last_kline_by_key[key] = candle
			return candle
		end
		if candle.opentime > prev.opentime
			_ws_closed_kline_by_key[key] = prev
			_ws_last_kline_by_key[key] = candle
		elseif candle.opentime == prev.opentime
			_ws_last_kline_by_key[key] = candle
		end
		return candle
	end
end

"Return latest websocket order snapshot maintained by KrakenFutures adapter."
function _wsorderssnapshot()
	lock(_ws_orders_state_lock) do
		return copy(_ws_orders_snapshot[])
	end
end

"Return latest websocket order heartbeat timestamp from KrakenFutures adapter state."
_wsordersheartbeat() = _ws_orders_last_update_dt[]

"Return latest websocket balances snapshot maintained by KrakenFutures adapter."
function _wsbalancessnapshot()
	lock(_ws_balances_state_lock) do
		return copy(_ws_balances_snapshot[])
	end
end

"Return latest websocket balances heartbeat timestamp from KrakenFutures adapter state."
_wsbalancesheartbeat() = _ws_balances_last_update_dt[]

function _update_ws_orders_snapshot!(df::DataFrame)
	lock(_ws_orders_state_lock) do
		_ws_orders_snapshot[] = copy(df)
		_ws_orders_last_update_dt[] = Dates.now(Dates.UTC)
	end
	return nothing
end

function _touch_ws_orders_heartbeat!()
	lock(_ws_orders_state_lock) do
		_ws_orders_last_update_dt[] = Dates.now(Dates.UTC)
	end
	return nothing
end

function _update_ws_balances_snapshot!(df::DataFrame)
	lock(_ws_balances_state_lock) do
		_ws_balances_snapshot[] = copy(df)
		_ws_balances_last_update_dt[] = Dates.now(Dates.UTC)
	end
	return nothing
end

function _touch_ws_balances_heartbeat!()
	lock(_ws_balances_state_lock) do
		_ws_balances_last_update_dt[] = Dates.now(Dates.UTC)
	end
	return nothing
end

function _ws_orderrow_from_dict(bc, entry::AbstractDict)
	oid = String(_tryget(entry, ["order_id", "orderid", "id", "orderId", "txid"], ""))
	oid == "" && return nothing
	row = _orderrow(bc, oid, Dict(entry))
	return row
end

function _ws_orders_df_from_payload(bc, payload)
	if payload isa DataFrame
		return copy(payload)
	end
	rows = emptyordersschema(bc)
	payload isa AbstractVector || return rows
	for item in payload
		entry = item isa AbstractDict ? Dict(item) : Dict{String, Any}()
		isempty(entry) && continue
		row = _ws_orderrow_from_dict(bc, entry)
		isnothing(row) && continue
		push!(rows, row)
	end
	return rows
end

function _ws_balances_df_from_payload(payload)
	if payload isa DataFrame
		return copy(payload)
	end
	df = DataFrame(coin=AbstractString[], locked=Float32[], free=Float32[], borrowed=Float32[], accruedinterest=Float32[])
	if payload isa AbstractDict
		payload = [payload]
	end
	payload isa AbstractVector || return df
	for item in payload
		entry = item isa AbstractDict ? Dict(item) : Dict{String, Any}()
		isempty(entry) && continue
		coinraw = _tryget(entry, ["asset", "coin", "currency", "ccy"], "")
		coin = _normalizeasset(String(coinraw))
		coin == "" && continue
		free = _numstrict(_firstpresent(entry, ["available", "free", "walletBalance"]), "ws balance $(coin) free")
		locked = _numstrict(_firstpresent(entry, ["hold", "locked", "initialMargin"]), "ws balance $(coin) locked")
		borrowed = _numstrict(_firstpresent(entry, ["borrowed", "borrow", "liability"]), "ws balance $(coin) borrowed")
		accruedinterest = _numstrict(_firstpresent(entry, ["accruedinterest", "interest"]), "ws balance $(coin) accruedinterest")
		push!(df, (coin=coin, locked=locked, free=free, borrowed=borrowed, accruedinterest=accruedinterest))
	end
	return df
end

function _noncemode()::Symbol
	raw = lowercase(strip(get(ENV, "KRAKEN_FUTURES_NONCE_MODE", "ms")))
	return raw == "ns" ? :ns : :ms
end

"Return current unix time in milliseconds as Int."
_nonce_ms_base()::Int = Int(floor(time() * 1000))

"Return base*2^(retry_ix-1) with overflow-safe scaling and upper cap."
function _capped_retry_jump(base::Int, retry_ix::Int, cap::Int)::Int
	retry_ix <= 1 && return min(base, cap)
	jump = min(base, cap)
	for _ in 2:retry_ix
		if jump >= (cap ÷ 2)
			return cap
		end
		jump *= 2
	end
	return min(jump, cap)
end

function _nonce_state_dir()::String
	dir = normpath(joinpath(EnvConfig.tradingfolder, "debug", "krakenfutures"))
	isdir(dir) || mkpath(dir)
	return dir
end

function _nonce_state_file(publickey::AbstractString)::String
	keyhash = bytes2hex(SHA.sha1(Vector{UInt8}(String(publickey))))
	return joinpath(_nonce_state_dir(), "nonce_floor_$(keyhash).json")
end

function _restore_nonce_floor!(bc)
	!_hascredentials(bc) && return nothing
	path = _nonce_state_file(bc.publickey)
	isfile(path) || return nothing
	try
		payload = JSON.parsefile(path; dicttype=Dict{String, Any})
		stored = Int(get(payload, "last_nonce", 0))
		now_ms = _nonce_ms_base()
		now_ns = Int(round(Dates.datetime2unix(Dates.now(Dates.UTC)) * 1_000_000_000))
		mode = _noncemode()
		if (mode == :ms) && (stored >= _nonce_ns_switch_threshold)
			(verbosity >= 1) && @warn "rebasing KrakenFutures ns-scale nonce floor to ms mode" stored_nonce=stored rebased_nonce=now_ms path
			stored = now_ms
		end
		use_ns = (mode == :ns) && (stored >= _nonce_ns_switch_threshold)
		nowbase = use_ns ? now_ns : now_ms
		max_future_skew = use_ns ? _nonce_floor_max_future_ns : _nonce_floor_max_future_ms
		rebased = false
		# Keep persistent nonce state in its current scale (ms or ns).
		if (stored > 0) && (stored > nowbase) && ((((stored - nowbase) > max_future_skew)) || ((stored ÷ max(nowbase, 1)) > _nonce_floor_poison_factor))
			(verbosity >= 1) && @warn "discarding poisoned KrakenFutures nonce floor and rebasing" stored_nonce=stored rebased_nonce=nowbase path
			stored = nowbase
			rebased = true
		end
		lock(_nonce_lock)
		try
			_last_nonce[] = max(_last_nonce[], stored)
		finally
			unlock(_nonce_lock)
		end
		rebased && _persist_nonce_floor!(bc, _last_nonce[])
		(verbosity >= 3) && println("restored KrakenFutures nonce floor from $(path), last_nonce=$(_last_nonce[])")
	catch err
		(verbosity >= 1) && @warn "failed to restore KrakenFutures nonce floor" path exception=(err, catch_backtrace())
	end
	return nothing
end

function _persist_nonce_floor!(bc, nonce::Int)
	!_hascredentials(bc) && return nothing
	path = _nonce_state_file(bc.publickey)
	tmppath = string(path, ".tmp")
	try
		open(tmppath, "w") do io
			write(io, JSON.json(Dict("last_nonce" => nonce, "updated_at_utc" => string(Dates.now(Dates.UTC)))))
		end
		mv(tmppath, path; force=true)
	catch err
		isfile(tmppath) && rm(tmppath; force=true)
		(verbosity >= 1) && @warn "failed to persist KrakenFutures nonce floor" path exception=(err, catch_backtrace())
	end
	return nothing
end

# Balance caching to avoid Kraken API rate limits (10-25 req/sec for futures)
# Cache TTL: 5 seconds. At 1 balance call/minute, this is well under the rate limit.
const _balance_cache_lock = ReentrantLock()
const _balance_cache = Ref{Union{Nothing, DataFrame}}(nothing)
const _balance_cache_time = Ref{Union{Nothing, DateTime}}(nothing)
const BALANCE_CACHE_TTL = Dates.Second(5)

"""
Cached KrakenFutures state used by higher-level trading modules.
"""
mutable struct KrakenFuturesCache <: XchAdapter.XchAdapterCache
	syminfodf::Union{Nothing, DataFrame}
	apirest::String
	publickey::String
	secretkey::String
	tradingpairepoch::UInt
	tradingpairinfo::Vector{NamedTuple}
end

KrakenFuturesCache(syminfodf::Union{Nothing, DataFrame}, apirest::String, publickey::String, secretkey::String) = KrakenFuturesCache(syminfodf, apirest, publickey, secretkey, UInt(0), NamedTuple[])

"""
Build a new `KrakenFuturesCache` and optionally preload symbol metadata.
"""
function KrakenFuturesCache(; autoloadexchangeinfo::Bool=true, apirest::Union{Nothing, AbstractString}=nothing, publickey::Union{Nothing, AbstractString}=nothing, secretkey::Union{Nothing, AbstractString}=nothing)
	resolved_apirest = _resolve_futures_apirest(apirest)
	keys = _resolve_credentials(publickey, secretkey)
	syminfo = _emptyexchangeinfo()
	if autoloadexchangeinfo
		try
			syminfo = _exchangeinfo(resolved_apirest)
		catch err
			(verbosity >= 1) && @warn "failed to load KrakenFutures exchange info: $(err)"
			syminfo = _emptyexchangeinfo()
		end
		if size(syminfo, 1) > 0
			targetquote = uppercase(EnvConfig.pairquote)
			filtered = syminfo[uppercase.(syminfo.quotecoin) .== targetquote, :]
			syminfo = size(filtered, 1) > 0 ? filtered : syminfo
			sort!(syminfo, :basecoin)
		end
	end
	bc = KrakenFuturesCache(syminfo, resolved_apirest, keys.publickey, keys.secretkey)
    EnvConfig.setcoinspath!(exchangeid(bc))
	EnvConfig.setpairquote!("USD")
	_restore_nonce_floor!(bc)
	return bc
end

executionorderspec(bc::KrakenFuturesCache, side::Symbol) = _executionorderspec(side)
exchangeid(bc::KrakenFuturesCache)::String = "KrakenFutures"

"Prepare direct Kraken Futures pair metadata for one Xch trading-pair epoch."
function preparetradingpairs!(bc::KrakenFuturesCache, pairrefs::Vector{XchAdapter.TradingPairRef})
	isempty(pairrefs) && (bc.tradingpairepoch = UInt(0); empty!(bc.tradingpairinfo); return nothing)
	epoch = pairrefs[1].epoch
	info = NamedTuple[]
	for ref in pairrefs
		@assert ref.epoch == epoch && ref.cfgindex > 0 "KrakenFutures pair reference must have matching nonzero epoch/index: pair=$(ref.pair) cfgindex=$(ref.cfgindex) epoch=$(ref.epoch)"
		@assert ref.cfgindex == length(info) + 1 "KrakenFutures pair references must be ordered by cfgindex: pair=$(ref.pair) cfgindex=$(ref.cfgindex) expected=$(length(info) + 1)"
		ix = findfirst(==(ref.pair), bc.syminfodf[!, :symbol])
		@assert !isnothing(ix) "KrakenFutures exchange info missing canonical trading pair=$(ref.pair)"
		row = bc.syminfodf[ix, :]
		push!(info, (pair=ref.pair, symbol=String(row.symbol), krakenpairname=String(row.krakenpairname), wsname=String(row.wsname), ticksize=row.ticksize, baseprecision=row.baseprecision, quoteprecision=row.quoteprecision, minbaseqty=row.minbaseqty, minquoteqty=row.minquoteqty, maxleveragebuy=row.maxleveragebuy, maxleveragesell=row.maxleveragesell))
	end
	bc.tradingpairepoch = epoch
	bc.tradingpairinfo = info
	return nothing
end

"Return prepared Kraken Futures metadata for a current pair reference."
function _preparedpairinfo(bc::KrakenFuturesCache, pairref::Union{Nothing, XchAdapter.TradingPairRef})
	isnothing(pairref) || pairref.epoch == 0 && return nothing
	@assert pairref.epoch == bc.tradingpairepoch "KrakenFutures pair epoch mismatch: pair=$(pairref.pair) ref.epoch=$(pairref.epoch) adapter.epoch=$(bc.tradingpairepoch)"
	@assert pairref.cfgindex > 0 && pairref.cfgindex <= length(bc.tradingpairinfo) "KrakenFutures invalid prepared pair index=$(pairref.cfgindex) for pair=$(pairref.pair) prepared=$(length(bc.tradingpairinfo))"
	info = bc.tradingpairinfo[pairref.cfgindex]
	@assert info.pair == pairref.pair "KrakenFutures pair index mismatch: ref.pair=$(pairref.pair) cfgindex=$(pairref.cfgindex) indexed.pair=$(info.pair)"
	return info
end

"Return latest websocket order snapshot using a cache handle."
function wsordersnapshot(bc::KrakenFuturesCache)
	_ = bc
	return _wsorderssnapshot()
end

"Return latest websocket order heartbeat timestamp using a cache handle."
function wsordersheartbeat(bc::KrakenFuturesCache)
	_ = bc
	return _wsordersheartbeat()
end

"Return latest websocket balances snapshot using a cache handle."
function wsbalancessnapshot(bc::KrakenFuturesCache)
	_ = bc
	return _wsbalancessnapshot()
end

"Return latest websocket balances heartbeat timestamp using a cache handle."
function wsbalancesheartbeat(bc::KrakenFuturesCache)
	_ = bc
	return _wsbalancesheartbeat()
end

"""Normalize Kraken Futures raw order status into Xch status vocabulary."""
function normalize_order_status(bc::KrakenFuturesCache, rawstatus::AbstractString)::String
	_ = bc
	st = lowercase(String(rawstatus))
	if st in ["untouched", "open", "new"]
		return "submitted"
	elseif st in ["filled", "closed"]
		return "closed"
	elseif st in ["cancelled", "canceled"]
		return "cancelled"
	elseif st in ["rejected"]
		return "rejected"
	end
	return st
end

function _authtargetpurpose()::String
	return EnvConfig.configmode == EnvConfig.test ? "testing" : "trading"
end

function _resolve_futures_apirest(apirest::Union{Nothing, AbstractString})::String
	if !isnothing(apirest) && String(apirest) != ""
		return String(apirest)
	end
	try
		auth = EnvConfig.Authentication(nothing; exchange="KrakenFutures", purpose=_authtargetpurpose())
		if !isnothing(auth.derivatives) && String(auth.derivatives) != ""
			return String(auth.derivatives)
		end
	catch
	end
	return KRAKEN_FUTURES_APIREST
end

function marketdataheartbeats(bc::KrakenFuturesCache)
	_ = bc
	lock(_marketdata_ws_symbol_lock) do
		return copy(_marketdata_ws_last_update_by_symbol)
	end
end

function marketdataheartbeat(bc::KrakenFuturesCache; symbol::Union{Nothing, AbstractString}=nothing)
	_ = bc
	if isnothing(symbol)
		return _marketdata_ws_last_update_dt[]
	end
	key = uppercase(String(symbol))
	lock(_marketdata_ws_symbol_lock) do
		return get(_marketdata_ws_last_update_by_symbol, key, nothing)
	end
end

function wsclosedkline(bc::KrakenFuturesCache, symbol::AbstractString, interval::AbstractString)
	_ = bc
	key = _klinekey(symbol, String(interval))
	lock(_ws_kline_state_lock) do
		return get(_ws_closed_kline_by_key, key, nothing)
	end
end

"""
Resolve Kraken credentials from explicit args, `EnvConfig`, or environment variables.
"""
function _resolve_credentials(publickey::Union{Nothing, AbstractString}, secretkey::Union{Nothing, AbstractString})
	if !isnothing(publickey) && !isnothing(secretkey)
		return (publickey=String(publickey), secretkey=String(secretkey))
	end

	cfgpublic = ""
	cfgsecret = ""
	try
		auth = EnvConfig.Authentication(nothing; exchange="KrakenFutures", purpose=_authtargetpurpose())
		cfgpublic = String(auth.key)
		cfgsecret = String(auth.secret)
	catch
		try
			if !isnothing(EnvConfig.authorization)
				auth = EnvConfig.authorization
				if !isnothing(auth.exchange) && String(auth.exchange) == "KrakenFutures"
					cfgpublic = String(auth.key)
					cfgsecret = String(auth.secret)
				end
			end
		catch
			cfgpublic = ""
			cfgsecret = ""
		end
	end

	envpublic = get(ENV, "KRAKEN_FUTURES_APIKEY", get(ENV, "KRAKEN_APIKEY", ""))
	envsecret = get(ENV, "KRAKEN_FUTURES_SECRET", get(ENV, "KRAKEN_SECRET", ""))

	resolvedpublic = isnothing(publickey) || (publickey == "") ? (cfgpublic != "" ? cfgpublic : envpublic) : String(publickey)
	resolvedsecret = isnothing(secretkey) || (secretkey == "") ? (cfgsecret != "" ? cfgsecret : envsecret) : String(secretkey)
	return (publickey=resolvedpublic, secretkey=resolvedsecret)
end

"""
Return `true` when API credentials are present in the cache.
"""
_hascredentials(bc::KrakenFuturesCache)::Bool = (bc.publickey != "") && (bc.secretkey != "")

"""
Get the first key present in `dict` from `keys`, otherwise return `default`.
"""
function _tryget(dict::Dict, keys::Vector{String}, default=nothing)
	for key in keys
		if haskey(dict, key)
			return dict[key]
		end
	end
	return default
end

"""
Convert request parameter dictionary to URL encoded query string.
"""
function _dict2paramsget(dict::Union{Dict, Nothing})::String
	if isnothing(dict) || isempty(dict)
		return ""
	end
	parts = String[]
	for key in sort!(collect(keys(dict)); by=string)
		value = dict[key]
		if value isa AbstractVector{<:AbstractString}
			for item in value
				push!(parts, string(HTTP.escapeuri(string(key)), "=", HTTP.escapeuri(String(item))))
			end
		else
			push!(parts, string(HTTP.escapeuri(string(key)), "=", HTTP.escapeuri(string(value))))
		end
	end
	return join(parts, "&")
end

"""
Convert request parameter dictionary to URL encoded body string.
"""
_dict2paramspost(dict::Union{Dict, Nothing})::String = _dict2paramsget(dict)

"""
Low-level HMAC implementation used for request signing.
"""
function _hmac(key::Vector{UInt8}, msg::Vector{UInt8}, hashf, blocksize::Int=64)
	if length(key) > blocksize
		key = hashf(key)
	end
	pad = blocksize - length(key)
	if pad > 0
		resize!(key, blocksize)
		key[end - pad + 1:end] .= 0
	end
	o_key_pad = key .⊻ 0x5c
	i_key_pad = key .⊻ 0x36
	return hashf(vcat(o_key_pad, hashf(vcat(i_key_pad, msg))))
end

"""
Compute futures private API signature using the KrakenEx-compatible algorithm.

Matches the signing logic from https://github.com/btschwertfeger/KrakenEx.jl:
  1. Concatenate: data (URL-encoded params) + nonce + endpoint (without `/derivatives` prefix)
  2. SHA256 the concatenated UTF-8 bytes → 32-byte digest
  3. HMAC-SHA512 the digest using base64-decoded secret → 64-byte MAC
  4. Base64-encode the MAC

This is the correct Kraken Futures REST API signature.
"""
function _futuressignature(sigendpoint::String, nonce::String, data::String, secret::String)::String
	decoded = try
		Base64.base64decode(secret)
	catch
		Vector{UInt8}(secret)
	end
	msg = SHA.sha256(Vector{UInt8}(data * nonce * sigendpoint))
	return Base64.base64encode(_hmac(decoded, msg, SHA.sha512, 128))
end

"""
Raise an error if API response indicates a failure.
"""
function _checkresponse(response::Dict, info::AbstractString)
	if haskey(response, "error")
		errors = response["error"]
		if (errors isa AbstractVector) && !isempty(errors)
			throw(ErrorException("API error in $(info): $(join(string.(errors), "; "))"))
		elseif (errors isa AbstractString) && (errors != "")
			throw(ErrorException("API error in $(info): $(errors)"))
		end
	end
	if haskey(response, "success") && (response["success"] isa Bool) && !response["success"]
		throw(ErrorException("API reported unsuccessful result in $(info): $(response)"))
	end
	if haskey(response, "result") && (response["result"] isa AbstractString)
		rs = lowercase(String(response["result"]))
		if rs in ["error", "failed", "failure"]
			resultvalue = String(response["result"])
			throw(ErrorException("API result=$(resultvalue) in $(info): $(response)"))
		end
	end
end

function _httpmemorycompaterror(err)::Bool
	msg = sprint(showerror, err)
	return (err isa MethodError) && occursin("SubArray{UInt8,1,Memory{UInt8}", msg) && occursin("SubArray{UInt8,1,Vector{UInt8}", msg)
end

function _isinvalidnonceerror(err)::Bool
	msg = lowercase(sprint(showerror, err))
	return occursin("invalid nonce", msg) || occursin("noncebelowthreshold", msg) || occursin("too_small", msg) || occursin("nonce too small", msg) || occursin("nonceduplicate", msg) || occursin("duplicate", msg)
end

function _isnoncetoosmallerror(err)::Bool
	msg = lowercase(sprint(showerror, err))
	return occursin("noncebelowthreshold", msg) || occursin("too_small", msg) || occursin("nonce too small", msg)
end

function _isnonceduplicateerror(err)::Bool
	msg = lowercase(sprint(showerror, err))
	return occursin("nonceduplicate", msg) || occursin("duplicate", msg)
end

function _isratelimiterror(err)::Bool
	return occursin("rate limit exceeded", lowercase(sprint(showerror, err)))
end

"Return a strictly increasing Kraken nonce. Default mode is ms; set KRAKEN_FUTURES_NONCE_MODE=ns to opt in to ns mode."
function _nextnonce(bc::KrakenFuturesCache)::String
	lock(_nonce_lock)
	try
		use_ns = _noncemode() == :ns
		candidate = use_ns ? Int(round(Dates.datetime2unix(Dates.now(Dates.UTC)) * 1_000_000_000)) : _nonce_ms_base()
		if candidate <= _last_nonce[]
			candidate = _last_nonce[] + (use_ns ? _nonce_ns_min_increment : _nonce_ms_min_increment)
		end
		_last_nonce[] = candidate
		_persist_nonce_floor!(bc, candidate)
		return string(candidate)
	finally
		unlock(_nonce_lock)
	end
end

function _downloadsrequest(method::AbstractString, url::AbstractString; headers=Pair{String, String}[], body::AbstractString="")::Dict
	attempts = 3
	method_upper = uppercase(String(method))
	while attempts > 0
		responseio = IOBuffer()
		try
			if method_upper == "GET"
				Downloads.request(String(url); method="GET", headers=headers, timeout=90.0, output=responseio)
			else
				Downloads.request(String(url); method=method_upper, headers=headers, timeout=90.0, input=IOBuffer(String(body)), output=responseio)
			end
			seekstart(responseio)
			return JSON.parse(String(take!(responseio)); dicttype=Dict{String, Any})
		catch err
			attempts -= 1
			msg = lowercase(sprint(showerror, err))
			istimeout = occursin("timed out", msg) || occursin("timeout", msg) || occursin("recv failure", msg)
			if istimeout && (attempts > 0)
				wait_s = 0.5 * (4 - attempts)
				(verbosity >= 2) && @warn "Downloads.request timeout; retrying fallback request" method=method_upper url attempts_left=attempts sleep_seconds=wait_s
				sleep(wait_s)
				continue
			end
			rethrow(err)
		end
	end
	error("unreachable")
end

"""
Convert value to a numeric scalar, returning `default` when parsing fails.
"""
function _num(value, default::Real=0.0)
	if isnothing(value)
		return default
	elseif value isa Real
		return (value)
	elseif value isa AbstractString
		return value == "" ? default : try
			parse(typeof(default), value)
		catch
			default
		end
	elseif value isa AbstractVector
		return isempty(value) ? default : _num(first(value), default)
	end
	return default
end

"Return the first present value for any of `keys` in `dict`, otherwise `nothing`."
function _firstpresent(dict::AbstractDict, keys::AbstractVector{<:AbstractString})
	for key in keys
		haskey(dict, key) && return dict[key]
	end
	return nothing
end

"Parse one numeric value strictly at an API boundary; throws on missing or malformed values."
function _numstrict(value, context::AbstractString)
	isnothing(value) && error("$(context) is missing")
	if value isa Real
		return value
	elseif value isa AbstractString
		s = strip(String(value))
		isempty(s) && error("$(context) must not be empty")
		try
			return parse(Float64, s)
		catch err
			error("$(context) must be numeric, got value=$(repr(value)) type=$(typeof(value)) parse_error=$(sprint(showerror, err))")
		end
	elseif value isa AbstractVector
		isempty(value) && error("$(context) must not be an empty vector")
		return _numstrict(first(value), context)
	end
	error("$(context) must be Real or numeric string, got type=$(typeof(value)) value=$(repr(value))")
end

"""
Convert value to `Int`, returning `default` when parsing fails.
"""
function _int(value, default::Int=0)::Int
	if isnothing(value)
		return default
	elseif value isa Integer
		return Int(value)
	elseif value isa Real
		return round(Int, value)
	elseif value isa AbstractString
		return value == "" ? default : try
			parse(Int, value)
		catch
			default
		end
	end
	return default
end

"Return `true` when instrument status allows trading requests."
function _istradablestatus(status)::Bool
	st = lowercase(String(status))
	return st in ["online", "post_only", "limit_only", "reduce_only", "trading"]
end

"Return decimal digits implied by a precision step size (e.g. 0.01 => 2)."
function _precisiondigits(step::Real, defaultdigits::Int=8)::Int
	step <= 0 && return defaultdigits
	d = round(Int, log10(1 / (step)))
	return max(d, 0)
end

"Return true when an exception text indicates a post-only rejection."
function _ispostonlyrejection(err)::Bool
	msg = lowercase(sprint(showerror, err))
	return occursin("post", msg) && occursin("only", msg)
end

"Return true when Kraken Futures rejects an order because cliOrdId is already used by an active order."
function _isclordidnotunique(err)::Bool
	msg = lowercase(sprint(showerror, err))
	return occursin("cl_ord_id not unique", msg) || occursin("cliordid not unique", msg) || occursin("duplicate cl_ord_id", msg) || occursin("duplicate cliordid", msg)
end

function _invalidate_openorders_cache!()
	lock(_openorders_cache_lock) do
		_openorders_cache[] = nothing
		_openorders_cache_time[] = nothing
	end
	return nothing
end

function _stale_openorders_cache_copy(maxage::Dates.Period)::Union{Nothing, DataFrame}
	return lock(_openorders_cache_lock) do
		now = Dates.now(Dates.UTC)
		if !isnothing(_openorders_cache[]) && !isnothing(_openorders_cache_time[])
			if (now - _openorders_cache_time[]) < maxage
				return copy(_openorders_cache[])
			end
		end
		return nothing
	end
end

function _upsert_openorders_cache_row!(row)::Nothing
	lock(_openorders_cache_lock) do
		if isnothing(_openorders_cache[])
			return nothing
		end
		df = copy(_openorders_cache[])
		ix = findfirst(==(String(row.orderid)), String.(df[!, :orderid]))
		if isnothing(ix)
			push!(df, row)
		else
			for col in names(df)
				df[ix, col] = getproperty(row, Symbol(col))
			end
		end
		_openorders_cache[] = df
		_openorders_cache_time[] = Dates.now(Dates.UTC)
	end
	return nothing
end

"Normalize limit order price/qty to exchange precision and min constraints."
function _normalizelimitorderparams(syminfo::DataFrameRow, basequantity::Real, limitprice::Real)
	pricedigits = _precisiondigits((syminfo.ticksize), 5)
	qtydigits = _precisiondigits((syminfo.baseprecision), 0)

	normprice = (round((limitprice), digits=pricedigits))
	normprice > 0f0 || throw(ArgumentError("normalized limitprice must be > 0, got $(normprice)"))

	normqty = (basequantity)
	minquote = (syminfo.minquoteqty)
	minbase = (syminfo.minbaseqty)
	if (minquote > 0.0) && ((normqty * (normprice)) < minquote)
		normqty = minquote / (normprice)
	end
	normqty = max(normqty, minbase)
	normqty = floor(normqty, digits=qtydigits)
	if normqty < minbase
		normqty = minbase
	end
	if (minquote > 0.0) && ((normqty * (normprice)) < minquote)
		normqty = ceil(minquote / (normprice), digits=qtydigits)
		normqty = max(normqty, minbase)
	end
	normqty > 0.0 || throw(ArgumentError("normalized basequantity must be > 0, got $(normqty) (input basequantity=$(basequantity), limitprice=$(limitprice), minbase=$(minbase), minquote=$(minquote), qtydigits=$(qtydigits))"))
	return (basequantity=(normqty), limitprice=normprice, qtydigits=qtydigits, pricedigits=pricedigits)
end

"Validate requested futures leverage before submitting Kraken futures orders."
function _validatemarginleverage(marginleverage::Signed)
	if marginleverage == 0
		return nothing
	end
	if !(1 <= marginleverage <= 50)
		throw(ArgumentError("Kraken futures leverage must be 0 or in 1:50, got $(marginleverage)"))
	end
	return nothing
end

"Parse one value into a positive leverage int, returning 0 when unavailable."
function _leverageint(value)::Int
	n = _int(value, 0)
	if n > 0
		return n
	end
	if value isa AbstractString
		s = replace(strip(String(value)), "x" => "")
		f = try
			parse(Float64, s)
		catch
			0.0
		end
		return f > 0 ? Int(round(f)) : 0
	end
	return 0
end

"Pick the best available max leverage from alternative metadata keys."
function _futuresmaxleverage(info::Dict, keys::Vector{String})::Int
	for key in keys
		if haskey(info, key)
			raw = info[key]
			if raw isa AbstractVector
				vals = Int[]
				for entry in raw
					lev = _leverageint(entry)
					lev > 0 && push!(vals, lev)
				end
				!isempty(vals) && return maximum(vals)
			else
				lev = _leverageint(raw)
				lev > 0 && return lev
			end
		end
	end
	return 0
end

"""
Convert API time values to UTC `DateTime`.
"""
function _todatetime(value)
	if value isa DateTime
		return value
	elseif value isa Integer
		return Dates.unix2datetime(value > 10^11 ? value ÷ 1000 : value)
	elseif value isa Real
		iv = round(Int, value)
		return Dates.unix2datetime(iv > 10^11 ? iv ÷ 1000 : iv)
	elseif value isa AbstractString
		s = strip(value)
		s = replace(s, "Z" => "")
		if s == ""
			return Dates.now(Dates.UTC)
		end
		try
			return DateTime(s)
		catch
		end
		try
			return DateTime(s, dateformat"yyyy-mm-ddTHH:MM:SS.s")
		catch
		end
		try
			return _todatetime(parse(Float64, s))
		catch
		end
	end
	return Dates.now(Dates.UTC)
end

"""
Build exchange info schema.
"""
function _emptyexchangeinfo()::DataFrame
	return DataFrame(
		symbol=String[],
		status=String[],
		basecoin=String[],
		quotecoin=String[],
		maxleveragebuy=Int[],
		maxleveragesell=Int[],
		ticksize=Float32[],
		baseprecision=Float32[],
		quoteprecision=Float32[],
		minbaseqty=Float32[],
		minquoteqty=Float32[],
		krakenpairname=String[],
		wsname=String[],
	)
end

"""
Generate a unique client order id with the robot prefix.
"""
function _next_client_order_id()::String
	(sessiontoken, n) = lock(_order_counter_lock) do
		if isempty(_order_session_token[])
			seedmix = (time_ns(), Base.Libc.getpid(), objectid(_order_counter_lock))
			tok = uppercase(string(abs(hash(seedmix)); base=16))
			_order_session_token[] = lpad(tok[1:min(end, 12)], 12, '0')
		end
		_order_counter[] += 1
		(_order_session_token[], _order_counter[])
	end
	return string(ROBOT_ORDER_PREFIX, sessiontoken, "-", n)
end

"""
Build open orders schema.
"""
function emptyordersschema(::KrakenFuturesCache)::DataFrame
	return DataFrame(
		orderid=String[],
		orderLinkId=String[],
		symbol=String[],
		side=String[],
		baseqty=Float32[],
		ordertype=String[],
		isLeverage=Bool[],
		timeinforce=String[],
		limitprice=Float32[],
		avgprice=Float32[],
		executedqty=Float32[],
		status=String[],
		created=DateTime[],
		updated=DateTime[],
		rejectreason=String[],
		reduceonly=Bool[],
		lastcheck=DateTime[],
	)
end

emptyorders(bc::KrakenFuturesCache)::DataFrame = emptyordersschema(bc)

"""
Normalize Kraken asset names.
"""
function _normalizeasset(asset::AbstractString)::String
	amap = Dict(
		"XBT" => "BTC",
		"XXBT" => "BTC",
		"XDG" => "DOGE",
		"XXDG" => "DOGE",
	)
	key = uppercase(asset)
	if key in keys(amap)
		return amap[key]
	end
	if startswith(key, "X") || startswith(key, "Z")
		return length(key) > 3 ? key[2:end] : key
	end
	return key
end

"""
Map normalized assets to Kraken futures naming.
"""
_asset2kraken(asset::AbstractString)::String = uppercase(asset) == "BTC" ? "XBT" : uppercase(asset)

"""
Convert futures feed symbol to normalized symbol.
"""
function _ws2symbol(wsname::AbstractString)::String
	s = uppercase(strip(wsname))
	s = replace(s, "PF_" => "", "PI_" => "", "FI_" => "", "IN_" => "")
	s = replace(s, "/" => "", "_" => "")
	for q in sort(_known_quotes, by=length, rev=true)
		if endswith(s, q) && (length(s) > length(q))
			base = _normalizeasset(s[1:end-length(q)])
			return string(base, q)
		end
	end
	return s
end

"""
Convert normalized symbol into a futures product id.
"""
function _symbol2ws(symbol::AbstractString)::String
	clean = uppercase(replace(symbol, "/" => "", "_" => ""))
	for q in sort(_known_quotes, by=length, rev=true)
		if endswith(clean, q) && (length(clean) > length(q))
			base = _asset2kraken(clean[1:end-length(q)])
			return string("PI_", base, q)
		end
	end
	return clean
end

"""
Normalize any Kraken symbol representation.
"""
_normalizepairsymbol(pair::AbstractString)::String = _ws2symbol(pair)

"""
Resolve the normalized internal symbol for a `(basecoin, quotecoin)` pair.
"""
function symboltoken(bc::KrakenFuturesCache, basecoin::AbstractString, quotecoin::AbstractString=EnvConfig.pairquote)::String
	base = _normalizeasset(basecoin)
	qtoken = uppercase(quotecoin)
	if !isnothing(bc.syminfodf) && (size(bc.syminfodf, 1) > 0)
		matchix = findfirst(row -> (uppercase(String(row.basecoin)) == base) && (uppercase(String(row.quotecoin)) == qtoken), eachrow(bc.syminfodf))
		if !isnothing(matchix)
			return uppercase(String(bc.syminfodf[matchix, :symbol]))
		end
	end
	return uppercase(base * qtoken)
end

"""
Resolve internal symbol to exchange symbol.
"""
function _symbol2pairname(bc::KrakenFuturesCache, symbol::AbstractString)::String
	sym = _normalizepairsymbol(symbol)
	if !isnothing(bc.syminfodf) && (size(bc.syminfodf, 1) > 0)
		ix = findfirst(==(sym), bc.syminfodf[!, :symbol])
		if !isnothing(ix)
			return bc.syminfodf[ix, :krakenpairname]
		end
	end
	return _symbol2ws(sym)
end

"""
Resolve exchange symbol to internal symbol.
"""
function _resultkey2symbol(bc::KrakenFuturesCache, key::AbstractString)::String
	if !isnothing(bc.syminfodf) && (size(bc.syminfodf, 1) > 0)
		ix = findfirst(==(key), bc.syminfodf[!, :krakenpairname])
		if !isnothing(ix)
			return bc.syminfodf[ix, :symbol]
		end
		ix = findfirst(==(key), bc.syminfodf[!, :wsname])
		if !isnothing(ix)
			return bc.syminfodf[ix, :symbol]
		end
	end
	return _normalizepairsymbol(key)
end

"""
Public REST helper.
"""
function HttpPublicRequest(bc::KrakenFuturesCache, method::AbstractString, endPoint::AbstractString, params::Union{Dict, Nothing}, info::AbstractString; baseurl::String=bc.apirest)
	url = baseurl * endPoint
	query = _dict2paramsget(params)
	if !isempty(query)
		url = string(url, "?", query)
	end
	body = try
		response = HTTP.request(method, url; retries=5, retry=true, readtimeout=60)
		JSON.parse(String(response.body); dicttype=Dict{String, Any})
	catch err
		if _httpmemorycompaterror(err)
			(verbosity >= 3) && @warn "HTTP.request compatibility fallback to Downloads.request" method url info
			_downloadsrequest(method, url)
		else
			rethrow(err)
		end
	end
	_checkresponse(body, info)
	return body
end

"""
Private REST helper for Kraken Futures authenticated endpoints.

Supports GET (query params in URL) and POST (params in body).
The signature endpoint is built as `/api/v3` + endPoint, matching
the algorithm used by KrakenEx (which strips the leading `/derivatives`).
"""
function HttpPrivateRequest(bc::KrakenFuturesCache, method::AbstractString, endPoint::AbstractString, params::Union{Dict, Nothing}, info::AbstractString; baseurl::String=bc.apirest, max_attempts::Int=20)
	if !_hascredentials(bc)
		throw(ArgumentError("credentials are required for $(info)"))
	end

	method = uppercase(method)

	# Cooldown gate for read-only endpoints
	if _isreadonlyprivateendpoint_futures(endPoint)
		lock(_private_rl_lock) do
			now = Dates.now(Dates.UTC)
			if !isnothing(_private_rl_cooldown_until[]) && (now < _private_rl_cooldown_until[])
				throw(ErrorException("KrakenFutures private read cooldown active until $(_private_rl_cooldown_until[])"))
			end
		end
	end

	# Diagnostics: count private endpoint calls for end-of-run summary only.
	lock(_private_call_counter_lock) do
		_private_call_counter[endPoint] = get(_private_call_counter, endPoint, 0) + 1
	end
	baseparams = isnothing(params) ? Dict{String, Any}() : Dict{String, Any}(string(k) => v for (k, v) in params)
	initial_attempts = max(1, max_attempts)
	attempts = initial_attempts
	last_error = nothing
	while attempts > 0
		reqparams = copy(baseparams)
		omit_nonce = _omitnonceforreadonlyenabled() && (method == "GET") && _isreadonlyprivateendpoint_futures(endPoint)
		nonce = omit_nonce ? "" : _nextnonce(bc)
		include_nonce_in_post = !omit_nonce && (method == "POST") && _includenonceinpostenabled()
		include_nonce_in_post && (reqparams["nonce"] = nonce)

		# Encode params as URL query string (used for both signature and request body/URL)
		paramstr = isempty(reqparams) ? "" : _dict2paramsget(reqparams)

		# Signature endpoint: strip leading /derivatives (Kraken docs use /api/v3/... for signing)
		sigendpoint = "/api/v3" * endPoint

		headers = [
			"Content-Type" => "application/x-www-form-urlencoded; charset=utf-8",
			"APIKey" => bc.publickey,
		]
		if !omit_nonce
			push!(headers, "Nonce" => nonce)
		end
		push!(headers, "Authent" => _futuressignature(sigendpoint, nonce, paramstr, bc.secretkey))

		body = try
			if method == "GET"
				url = isempty(paramstr) ? baseurl * endPoint : baseurl * endPoint * "?" * paramstr
				# Keep retries at this layer disabled so nonce changes between attempts.
				# The surrounding attempts loop already handles retries with fresh nonce values.
				response = HTTP.request("GET", url, headers; retries=0, readtimeout=60)
				JSON.parse(String(response.body); dicttype=Dict{String, Any})
			else
				# Use Downloads for private POST to keep request behavior aligned with the
				# validated external curl/Downloads probes for Kraken Futures auth.
				_downloadsrequest("POST", baseurl * endPoint; headers=Pair{String, String}[String(k) => String(v) for (k, v) in headers], body=paramstr)
			end
		catch err
			if _httpmemorycompaterror(err)
				(verbosity >= 3) && @warn "HTTP.request compatibility fallback to Downloads.request" method endpoint=endPoint info
				hvec = Pair{String, String}[String(k) => String(v) for (k, v) in headers]
				if method == "GET"
					url = isempty(paramstr) ? baseurl * endPoint : baseurl * endPoint * "?" * paramstr
					_downloadsrequest("GET", url; headers=hvec)
				else
					_downloadsrequest("POST", baseurl * endPoint; headers=hvec, body=paramstr)
				end
			elseif occursin("econnreset", lowercase(sprint(showerror, err))) || occursin("connection reset", lowercase(sprint(showerror, err))) || occursin("timed out", lowercase(sprint(showerror, err))) || occursin("timeout", lowercase(sprint(showerror, err))) || occursin("recv failure", lowercase(sprint(showerror, err)))
				attempts -= 1
				retry_ix = initial_attempts - attempts
				wait_s = min(5.0, 0.25 * retry_ix)
				last_error = err
				(verbosity >= 1) && @warn "KrakenFutures private transport error; retrying request" endpoint=endPoint attempts_left=attempts sleep_seconds=wait_s exception=sprint(showerror, err)
				sleep(wait_s)
				continue
			else
				rethrow(err)
			end
		end

		try
			_checkresponse(body, info)
			return body
		catch err
			last_error = err
			attempts -= 1
			if _isratelimiterror(err) && (attempts > 0)
				lock(_private_rl_lock) do
					now = Dates.now(Dates.UTC)
					until = now + PRIVATE_READ_COOLDOWN
					if isnothing(_private_rl_cooldown_until[]) || (until > _private_rl_cooldown_until[])
						_private_rl_cooldown_until[] = until
					end
				end
				if _isreadonlyprivateendpoint_futures(endPoint)
					rethrow(err)
				end
				retry_ix = initial_attempts - attempts
				wait_s = min(30.0, 2.0 ^ retry_ix)
				(verbosity >= 1) && @warn "Kraken futures private rate limit hit; retrying request" endpoint=endPoint attempts_left=attempts sleep_seconds=wait_s
				sleep(wait_s)
				continue
			end
			if _isinvalidnonceerror(err) && (attempts > 0)
				retry_ix = initial_attempts - attempts
				isdup = _isnonceduplicateerror(err)
				if isdup && !_isreadonlyprivateendpoint_futures(endPoint) && (retry_ix >= 3)
					throw(ErrorException("persistent Kraken futures nonceDuplicate on endpoint=$(endPoint) after $(retry_ix) retries. Remediation: use a dedicated API key for this bot, ensure no other process/client uses the same key, or rotate to a fresh key and restart."))
				end
				wait_s = isdup ? min(60.0, 2.0 ^ max(0, retry_ix - 1)) : min(1.0, 0.1 * retry_ix)
				errmsg = sprint(showerror, err)
				nonce_floor = let
					# Keep nonce recovery bounded while allowing one-way ms -> ns upshift.
					lock(_nonce_lock)
					try
						now_ms = _nonce_ms_base()
						now_ns = Int(round(Dates.datetime2unix(Dates.now(Dates.UTC)) * 1_000_000_000))
						use_ns = _noncemode() == :ns
						if _last_nonce[] < (use_ns ? now_ns : now_ms)
							_last_nonce[] = use_ns ? now_ns : now_ms
						end
						jump = if use_ns
							isdup ?
								_capped_retry_jump(60_000_000_000_000, retry_ix, 5_000_000_000_000_000) :
								_capped_retry_jump(50_000_000_000, retry_ix, 5_000_000_000_000_000)
						else
							isdup ?
								_capped_retry_jump(600_000, retry_ix, 50_000_000_000) :
								_capped_retry_jump(50_000, retry_ix, 50_000_000_000)
						end
						base = max(use_ns ? now_ns : now_ms, _last_nonce[])
						candidate = base > (typemax(Int) - jump) ? typemax(Int) - 1 : (base + jump)
						_last_nonce[] = candidate
						_persist_nonce_floor!(bc, candidate)
						_last_nonce[]
					finally
						unlock(_nonce_lock)
					end
				end
				(verbosity >= 1) && @warn "Kraken futures invalid nonce; retrying private request" endpoint=endPoint attempts_left=attempts sleep_seconds=wait_s duplicate=isdup nonce_floor=nonce_floor error_message=errmsg
				sleep(wait_s)
				continue
			end
			rethrow(err)
		end
	end
	throw(last_error)
end

"""
Load futures instruments and map into exchange info schema.
"""
function _exchangeinfo(apirest::String, symbol=nothing)::DataFrame
	tmp = KrakenFuturesCache(_emptyexchangeinfo(), apirest, "", "")
	df = _emptyexchangeinfo()

	response = HttpPublicRequest(tmp, "GET", "/instruments", nothing, "futures instruments")
	instruments = _tryget(response, ["instruments"], Any[])
	if !(instruments isa AbstractVector)
		instruments = Any[]
	end

	for raw in instruments
		info = Dict(raw)
		pairname = String(_tryget(info, ["symbol", "instrument", "product_id"], ""))
		pairname == "" && continue

		wsname = String(_tryget(info, ["underlying", "symbol", "product_id"], pairname))
		symbolname = _ws2symbol(wsname)

		quotecoin = ""
		basecoin = ""
		for q in sort(_known_quotes, by=length, rev=true)
			if endswith(symbolname, q) && (length(symbolname) > length(q))
				quotecoin = q
				basecoin = symbolname[1:end-length(q)]
				break
			end
		end
		basecoin = _normalizeasset(basecoin)

		if (basecoin == "") || (quotecoin == "")
			continue
		end

		tradable = _tryget(info, ["tradeable", "enabled", "is_active"], true)
		status = (tradable isa Bool) ? (tradable ? "online" : "offline") : String(tradable)
		ticksize = _num(_tryget(info, ["tickSize", "tick_size", "priceIncrement"], 0.01), 0.01f0)
		baseprecision = _num(_tryget(info, ["contractSize", "qtyIncrement", "qty_increment"], 1.0), 1.0f0)
		minbaseqty_raw = _num(_tryget(info, ["minimumOrderSize", "minOrderSize", "qtyIncrement"], 0.0), 0.0f0)
		# Futures contracts often require integer contract counts; if explicit minimum is
		# missing/zero, fall back to qty increment (contract size) as effective minimum.
		minbaseqty = max(minbaseqty_raw, baseprecision)
		minquoteqty = _num(_tryget(info, ["minimumOrderValue", "minOrderValue", "notionalMinimum", "notional_min"], 0.0), 0.0f0)
		maxleveragebuy = _futuresmaxleverage(info, ["maxLeverageBuy", "maxLeverageLong", "maxLeverage", "maxLeverageValue", "max_leverage", "leverageCap"])
		maxleveragesell = _futuresmaxleverage(info, ["maxLeverageSell", "maxLeverageShort", "maxLeverage", "maxLeverageValue", "max_leverage", "leverageCap"])

		push!(df, (
			symbol=symbolname,
			status=status,
			basecoin=basecoin,
			quotecoin=quotecoin,
			maxleveragebuy=maxleveragebuy,
			maxleveragesell=maxleveragesell,
			ticksize=ticksize,
			baseprecision=baseprecision,
			quoteprecision=ticksize,
			minbaseqty=minbaseqty,
			minquoteqty=minquoteqty,
			krakenpairname=pairname,
			wsname=wsname,
		))
	end

	if size(df, 1) == 0
		# Fallback to spot metadata so interface remains usable.
		spot = HttpPublicRequest(tmp, "GET", "/0/public/AssetPairs", nothing, "spot asset pairs fallback"; baseurl=KRAKEN_SPOT_APIREST)
		result = _tryget(spot, ["result"], Dict{String, Any}())
		if result isa AbstractDict
			for (pairname, rawinfo) in result
				pairname == "last" && continue
				info = Dict(rawinfo)
				wsname = String(_tryget(info, ["wsname"], pairname))
				symbolname = _ws2symbol(wsname)
				quotecoin = ""
				basecoin = ""
				for q in sort(_known_quotes, by=length, rev=true)
					if endswith(symbolname, q) && (length(symbolname) > length(q))
						quotecoin = q
						basecoin = symbolname[1:end-length(q)]
						break
					end
				end
				basecoin = _normalizeasset(basecoin)
				if (basecoin == "") || (quotecoin == "")
					continue
				end
				ticksize = (10.0^-_int(_tryget(info, ["pair_decimals"], 5), 5))
				baseprecision = (10.0^-_int(_tryget(info, ["lot_decimals"], 8), 8))
				minbaseqty_raw = _num(_tryget(info, ["ordermin"], "0"), 0f0)
				minbaseqty = max(minbaseqty_raw, baseprecision)
				minquoteqty = _num(_tryget(info, ["costmin"], "0"), 0f0)
				status = String(_tryget(info, ["status"], "online"))
				push!(df, (
					symbol=symbolname,
					status=status,
					basecoin=basecoin,
					quotecoin=quotecoin,
					maxleveragebuy=0,
					maxleveragesell=0,
					ticksize=ticksize,
					baseprecision=baseprecision,
					quoteprecision=ticksize,
					minbaseqty=minbaseqty,
					minquoteqty=minquoteqty,
					krakenpairname=String(pairname),
					wsname=wsname,
				))
			end
		end
	end

	if !isnothing(symbol)
		sym = _normalizepairsymbol(String(symbol))
		return df[df.symbol .== sym, :]
	end
	return sort!(df, :symbol)
end

"""
Return cached exchange info.
"""
exchangeinfo(bc::KrakenFuturesCache, symbol=nothing) = isnothing(symbol) ? bc.syminfodf : bc.syminfodf[bc.syminfodf.symbol .== _normalizepairsymbol(String(symbol)), :]

"""
Return one symbol info row or `nothing`.
"""
function symbolinfo(bc::KrakenFuturesCache, symbol::AbstractString)::Union{Nothing, DataFrameRow}
	sym = _normalizepairsymbol(symbol)
	if isnothing(bc.syminfodf) || (size(bc.syminfodf, 1) == 0)
		return nothing
	end
	ix = findfirst(==(sym), bc.syminfodf[!, :symbol])
	return isnothing(ix) ? nothing : bc.syminfodf[ix, :]
end

"Return side-specific Kraken futures leverage caps for a symbol."
function marginlimits(bc::KrakenFuturesCache, symbol::AbstractString)
	syminfo = symbolinfo(bc, symbol)
	if isnothing(syminfo)
		return (maxleveragebuy=0, maxleveragesell=0)
	end
	return (
		maxleveragebuy=hasproperty(syminfo, :maxleveragebuy) ? Int(syminfo.maxleveragebuy) : 0,
		maxleveragesell=hasproperty(syminfo, :maxleveragesell) ? Int(syminfo.maxleveragesell) : 0,
	)
end

"Return true when futures metadata permits requested side/leverage for this symbol."
function marginpermitted(bc::KrakenFuturesCache, symbol::AbstractString, orderside::AbstractString, marginleverage::Signed)::Bool
	marginleverage <= 0 && return true
	limits = marginlimits(bc, symbol)
	side = lowercase(String(orderside))
	maxlev = side == "buy" ? limits.maxleveragebuy : limits.maxleveragesell
	# If metadata lacks leverage caps (0), keep behavior permissive and defer to exchange.
	maxlev == 0 && return true
	return maxlev >= Int(marginleverage)
end

symbolinfo(bc::KrakenFuturesCache, basecoin::AbstractString, quotecoin::AbstractString) = symbolinfo(bc, symboltoken(bc, basecoin, quotecoin))

"""
Validate one symbol row.
"""
function validsymbol(bc::KrakenFuturesCache, sym::Union{Nothing, DataFrameRow})::Bool
	if isnothing(sym)
		return false
	end
	return uppercase(sym.quotecoin) == uppercase(EnvConfig.pairquote) && _istradablestatus(sym.status)
end

"""
Validate symbol by name.
"""
validsymbol(bc::KrakenFuturesCache, symbol::AbstractString)::Bool = validsymbol(bc, symbolinfo(bc, symbol))
function validsymbol(bc::KrakenFuturesCache, basecoin::AbstractString, quotecoin::AbstractString)::Bool
	sym = symbolinfo(bc, basecoin, quotecoin)
	return !isnothing(sym) && (uppercase(String(sym.quotecoin)) == uppercase(quotecoin)) && _istradablestatus(sym.status)
end

"""
Return exchange server time.
"""
function servertime(bc::KrakenFuturesCache)::DateTime
	while true
		try
			response = HttpPublicRequest(bc, "GET", "/tickers", nothing, "futures server time")
			st = _tryget(response, ["serverTime", "server_time"], nothing)
			return isnothing(st) ? Dates.now(Dates.UTC) : _todatetime(st)
		catch err
			(verbosity >= 1) && @warn "KrakenFutures server time unavailable; retrying" retry_seconds=SERVERTIME_RETRY_SECONDS exception=sprint(showerror, err)
			sleep(SERVERTIME_RETRY_SECONDS)
		end
	end
end

"""
Parse one ticker object into Bybit-compatible fields.
"""
function _tickerrow(bc::KrakenFuturesCache, key::AbstractString, ticker::Dict)
	ask = _numstrict(_firstpresent(ticker, ["ask", "askPrice", "bestAsk", "ask_price"]), "ticker $(key) ask")
	bid = _numstrict(_firstpresent(ticker, ["bid", "bidPrice", "bestBid", "bid_price"]), "ticker $(key) bid")
	lastprice = _numstrict(_firstpresent(ticker, ["last", "lastPrice", "markPrice", "last_price"]), "ticker $(key) lastprice")
	openprice = _numstrict(_firstpresent(ticker, ["open24h", "open", "openPrice"]), "ticker $(key) openprice")
	basevolume = _numstrict(_firstpresent(ticker, ["volume24h", "vol24h", "volume"]), "ticker $(key) basevolume")
	quotevolume = _numstrict(_firstpresent(ticker, ["turnover24h", "quoteVolume", "volumeQuote", "volumeQuote24h"]), "ticker $(key) quotevolume")
	pricechangepercent = openprice == 0f0 ? _numstrict(_firstpresent(ticker, ["price24hPcnt", "change"]), "ticker $(key) pricechangepercent") : ((lastprice - openprice) / openprice)
	symbol = _resultkey2symbol(bc, key)
	return (askprice=ask, bidprice=bid, lastprice=lastprice, quotevolume24h=quotevolume, pricechangepercent=pricechangepercent, symbol=symbol)
end

"""
Return ticker info in Bybit-compatible shape.
"""
function get24h(bc::KrakenFuturesCache, symbol=nothing)
	out = DataFrame(askprice=Float32[], bidprice=Float32[], lastprice=Float32[], quotevolume24h=Float32[], pricechangepercent=Float32[], symbol=String[])

	try
		response = HttpPublicRequest(bc, "GET", "/tickers", nothing, "futures ticker")
		tickers = _tryget(response, ["tickers"], Any[])
		if tickers isa AbstractVector
			for raw in tickers
				ticker = Dict(raw)
				key = String(_tryget(ticker, ["symbol", "product_id", "instrument"], ""))
				key == "" && continue
				row = _tickerrow(bc, key, ticker)
				if isnothing(symbol) || (row.symbol == _normalizepairsymbol(String(symbol)))
					push!(out, row)
				end
			end
		end
	catch err
		(verbosity >= 1) && @warn "futures ticker request failed, trying spot-style fallback: $(err)"
	end

	if size(out, 1) == 0
		pairsdf = isnothing(symbol) ? exchangeinfo(bc) : exchangeinfo(bc, symbol)
		if !isnothing(pairsdf) && (size(pairsdf, 1) > 0)
			pairs = pairsdf[!, :krakenpairname]
			batchesize = 20
			for ix in 1:batchesize:length(pairs)
				lastix = min(ix + batchesize - 1, length(pairs))
				pairbatch = pairs[ix:lastix]
				params = Dict("pair" => join(pairbatch, ","))
				response = HttpPublicRequest(bc, "GET", "/0/public/Ticker", params, "spot ticker fallback"; baseurl=KRAKEN_SPOT_APIREST)
				result = _tryget(response, ["result"], Dict{String, Any}())
				if result isa AbstractDict
					for (key, rawticker) in result
						ticker = Dict(rawticker)
						row = _tickerrow(bc, key, ticker)
						if isnothing(symbol) || (row.symbol == _normalizepairsymbol(String(symbol)))
							push!(out, row)
						end
					end
				end
			end
		end
	end

	return isnothing(symbol) ? out : (size(out, 1) > 0 ? out[1, :] : nothing)
end

"""
Convert OHLC payload into Ohlcv-compatible DataFrame.
"""
function _convertklines(klines)::DataFrame
	df = DataFrame(opentime=DateTime[], open=Float32[], high=Float32[], low=Float32[], close=Float32[], basevolume=Float32[])
	for row in klines
		if row isa AbstractDict
			r = Dict(row)
			push!(df, (
				opentime=_todatetime(_tryget(r, ["time", "t", "interval_begin"], Dates.now(Dates.UTC))),
				open=_num(_tryget(r, ["open", "o"], 0), 0f0),
				high=_num(_tryget(r, ["high", "h"], 0), 0f0),
				low=_num(_tryget(r, ["low", "l"], 0), 0f0),
				close=_num(_tryget(r, ["close", "c"], 0), 0f0),
				basevolume=_num(_tryget(r, ["volume", "v"], 0), 0f0),
			))
		elseif row isa AbstractVector
			length(row) < 6 && continue
			push!(df, (
				opentime=_todatetime(row[1]),
				open=_num(row[2]),
				high=_num(row[3]),
				low=_num(row[4]),
				close=_num(row[5]),
				basevolume=_num(row[6]),
			))
		end
	end
	return sort!(df, :opentime)
end

"""
Return OHLC candles in Ohlcv-compatible format.
"""
function getklines(bc::KrakenFuturesCache, symbol; startDateTime=nothing, endDateTime=nothing, interval="1m")
	@assert interval in keys(_interval2minutes) "unknown interval=$(interval)"
	pairname = _symbol2pairname(bc, String(symbol))

	# Kraken Futures charts API: https://futures.kraken.com/api/charts/v1/trade/{symbol}/{interval}
	# Returns last 2000 candles; date filtering is done locally after fetching.
	klines = Any[]
	try
		endpoint = "/trade/$(pairname)/$(interval)"
		response = HttpPublicRequest(bc, "GET", endpoint, nothing, "futures candles"; baseurl=KRAKEN_CHARTS_APIREST)
		candles = _tryget(response, ["candles"], Any[])
		if candles isa AbstractVector
			klines = candles
		end
	catch err
		(verbosity >= 1) && @warn "futures candles request failed: $(err)"
	end

	df = _convertklines(klines)
	if !isnothing(startDateTime)
		df = df[df.opentime .>= startDateTime, :]
	end
	if !isnothing(endDateTime)
		df = df[df.opentime .<= endDateTime, :]
	end
	return df
end

"""
Return account overview.
"""
function account(bc::KrakenFuturesCache)
	if !_hascredentials(bc)
		return Dict{String, Any}()
	end
	return HttpPrivateRequest(bc, "GET", "/accounts", nothing, "futures account")
end

"Case-insensitive dictionary lookup returning the first matching key value."
function _dictgetci(d::AbstractDict, keys::AbstractVector{<:AbstractString}, default=nothing)
	for wanted in keys
		wl = lowercase(String(wanted))
		for (k, v) in d
			if lowercase(String(k)) == wl
				return v
			end
		end
	end
	return default
end

"Parse one account metric from a futures account dictionary."
function _accountfloat(d::AbstractDict, keys::AbstractVector{<:AbstractString}, default::Float64=0.0)::Float64
	return (_num(_dictgetci(d, keys, default), (default)))
end

"Return exchange-concept account capacity metrics for Kraken Futures."
function accountcapacity(bc::KrakenFuturesCache)
	if !_hascredentials(bc)
		return (
			equity_quote=0.0,
			available_opening_quote=0.0,
			available_long_quote=0.0,
			available_short_quote=0.0,
			initial_margin_quote=0.0,
			maintenance_margin_quote=0.0,
			source="KrakenFutures:no_credentials",
		)
	end

	acct = account(bc)
	ad = acct isa AbstractDict ? Dict(acct) : Dict{Any, Any}()
	accounts = _tryget(ad, ["accounts"], Dict())
	if !(accounts isa AbstractDict)
		return (
			equity_quote=0.0,
			available_opening_quote=0.0,
			available_long_quote=0.0,
			available_short_quote=0.0,
			initial_margin_quote=0.0,
			maintenance_margin_quote=0.0,
			source="KrakenFutures:accounts_missing",
		)
	end

	flex = haskey(accounts, "flex") ? Dict(accounts["flex"]) : Dict{Any, Any}()
	equity_quote = _accountfloat(flex, ["marginEquity", "equity", "accountEquity"], 0.0)
	available_quote = _accountfloat(flex, ["availableMargin", "availableFunds", "available"], 0.0)
	initial_margin_quote = _accountfloat(flex, ["initialMargin", "initialMarginWithOrders"], 0.0)
	maintenance_margin_quote = _accountfloat(flex, ["maintenanceMargin", "maintenanceMarginWithOrders"], 0.0)

	# Fallback when flex keys are sparse: use quote cash balance from cash account.
	if available_quote <= 0.0
		if haskey(accounts, "cash")
			cash = Dict(accounts["cash"])
			balmap = _tryget(cash, ["balances"], Dict())
			if balmap isa AbstractDict
				quotecoin = uppercase(String(EnvConfig.pairquote))
				for (coin, val) in balmap
					if uppercase(_normalizeasset(String(coin))) == quotecoin
						available_quote += max(0.0, (_num(val, 0f0)))
					end
				end
			end
		end
	end

	if equity_quote <= 0.0 && ((available_quote > 0.0) || (initial_margin_quote > 0.0))
		equity_quote = available_quote + initial_margin_quote
	end

	return (
		equity_quote=max(0.0, equity_quote),
		available_opening_quote=max(0.0, available_quote),
		available_long_quote=max(0.0, available_quote),
		available_short_quote=max(0.0, available_quote),
		initial_margin_quote=max(0.0, initial_margin_quote),
		maintenance_margin_quote=max(0.0, maintenance_margin_quote),
		source="KrakenFutures:flex_accounts",
	)
end

"""
Return explicit per-base futures position quantities from `/openpositions`.
"""
function positionsnapshot(bc::KrakenFuturesCache)::DataFrame
	df = DataFrame(coin=String[], long_qty=Float32[], short_qty=Float32[])
	if !_hascredentials(bc)
		return df
	end

	acc = Dict{String, Tuple{Float32, Float32}}()
	posresp = HttpPrivateRequest(bc, "GET", "/openpositions", nothing, "futures open positions")
	rawpositions = _tryget(posresp, ["openPositions", "positions", "elements", "open_positions"], Any[])
	if !(rawpositions isa AbstractVector)
		return df
	end

	for raw in rawpositions
		entry = Dict(raw)
		rawpair = String(_tryget(entry, ["symbol", "pair", "instrument", "market", "product_id"], ""))
		symbol = _resultkey2symbol(bc, rawpair)
		basecoin = ""
		for q in sort(_known_quotes, by=length, rev=true)
			if endswith(symbol, q) && (length(symbol) > length(q))
				basecoin = _normalizeasset(symbol[1:end-length(q)])
				break
			end
		end
		basecoin == "" && continue

		sizevalue = (_num(_tryget(entry, ["size", "qty", "positionSize", "amount", "contracts", "vol"], 0), 0f0))
		side = lowercase(String(_tryget(entry, ["side", "direction"], "")))
		islong = side in ["buy", "long"]
		isshort = side in ["sell", "short"]
		if !islong && !isshort
			islong = sizevalue > 0.0
			isshort = sizevalue < 0.0
		end
		qty = abs((sizevalue))
		qty <= 0f0 && continue

		prev = get(acc, basecoin, (0f0, 0f0))
		if islong
			acc[basecoin] = (prev[1] + qty, prev[2])
		elseif isshort
			acc[basecoin] = (prev[1], prev[2] + qty)
		end
	end

	for (coin, qtys) in acc
		push!(df, (coin=uppercase(String(coin)), long_qty=qtys[1], short_qty=qtys[2]))
	end
	return df
end

"""
Convert one raw order entry into standardized row shape.
"""
function _orderrow(bc::KrakenFuturesCache, orderid::AbstractString, entry::Dict)
	descr = haskey(entry, "descr") ? Dict(entry["descr"]) : entry
	rawpair = String(_tryget(descr, ["pair", "symbol", "instrument", "product_id"], ""))
	symbol = _resultkey2symbol(bc, rawpair)
	side = lowercase(String(_tryget(descr, ["type", "side", "direction"], "buy"))) == "buy" ? "Buy" : "Sell"
	ordertype = titlecase(String(_tryget(descr, ["ordertype", "orderType", "order_type"], "limit")))
	executedqty = _numstrict(_firstpresent(entry, ["vol_exec", "filled", "filledSize"]), "order $(orderid) executedqty")
	# Kraken Futures open orders frequently expose `unfilledSize` instead of `size`/`qty`.
	# Reconstruct total order qty as filled + unfilled when direct total fields are absent.
	unfilledqty = _numstrict(_firstpresent(entry, ["unfilledSize", "remainingSize"]), "order $(orderid) unfilledqty")
	baseqty = _numstrict(_firstpresent(entry, ["vol", "qty", "size", "orderQty"]), "order $(orderid) baseqty")
	limitprice = _numstrict(_firstpresent(descr, ["price", "limitPrice"]), "order $(orderid) limitprice")
	avgprice = _numstrict(_firstpresent(entry, ["avgPrice", "fillPrice", "price"]), "order $(orderid) avgprice")
	status = lowercase(String(_tryget(entry, ["status", "orderStatus"], "open")))
	created = _todatetime(_tryget(entry, ["opentm", "created", "timestamp", "createdTime"], Dates.now(Dates.UTC)))
	updated = _todatetime(_tryget(entry, ["updated", "updatedTime", "lastUpdateTime"], created))
	leverage = _numstrict(_firstpresent(descr, ["leverage"]), "order $(orderid) leverage")
	tif = String(_tryget(descr, ["timeinforce", "timeInForce"], "GTC"))
	orderLinkId = String(_tryget(entry, ["cliOrdId", "clientOrderId", "cl_ord_id"], ""))
	rawreduceonly = _tryget(entry, ["reduceOnly", "reduce_only"], _tryget(descr, ["reduceOnly", "reduce_only"], false))
	reduceonly = rawreduceonly isa Bool ? rawreduceonly : lowercase(String(rawreduceonly)) in ["true", "1", "yes"]
	return (
		orderid=String(orderid),
		orderLinkId=orderLinkId,
		symbol=symbol,
		side=side,
		baseqty=baseqty,
		ordertype=ordertype,
		isLeverage=leverage > 1f0,
		timeinforce=tif,
		limitprice=limitprice,
		avgprice=avgprice,
		executedqty=executedqty,
		status=status,
		created=created,
		updated=updated,
		rejectreason="",
		reduceonly=reduceonly,
		lastcheck=Dates.now(Dates.UTC),
	)
end

"""
Return open orders in Bybit-compatible shape.
"""
function openorders(bc::KrakenFuturesCache; symbol=nothing, orderid=nothing, orderLinkId=nothing)
	out = emptyordersschema(bc)
	!_hascredentials(bc) && return out
	symbolspec = isnothing(symbol) ? nothing : _normalizepairsymbol(String(symbol))
	orderlinkspec = isnothing(orderLinkId) ? nothing : String(orderLinkId)

	# Read-through cache to reduce pressure on private /openorders endpoint.
	if isnothing(orderid) && isnothing(symbol)
		cached = _stale_openorders_cache_copy(OPENORDERS_CACHE_TTL)
		if !isnothing(cached)
			if !isnothing(orderlinkspec)
				return cached[cached.orderLinkId .== orderlinkspec, :]
			end
			return cached
		end
	end

	params = Dict{String, Any}()
	!isnothing(orderid) && (params["order_id"] = String(orderid))
	response = nothing
	try
		response = HttpPrivateRequest(bc, "GET", "/openorders", isempty(params) ? nothing : params, "futures open orders")
	catch err
		if isnothing(orderid) && isnothing(symbol)
			fallback = _stale_openorders_cache_copy(OPENORDERS_CACHE_MAX_STALE)
			if !isnothing(fallback)
				age = lock(_openorders_cache_lock) do
					now = Dates.now(Dates.UTC)
					isnothing(_openorders_cache_time[]) ? Dates.Millisecond(0) : (now - _openorders_cache_time[])
				end
				(verbosity >= 1) && @warn "futures OpenOrders request failed; returning stale cached open orders" age exception=sprint(showerror, err)
				!isnothing(orderlinkspec) && return fallback[fallback.orderLinkId .== orderlinkspec, :]
				return fallback
			end
		end
		rethrow(err)
	end
	orders = _tryget(response, ["openOrders", "orders"], Any[])
	if orders isa AbstractVector
		for raw in orders
			entry = Dict(raw)
			oid = String(_tryget(entry, ["order_id", "id", "orderId", "txid"], ""))
			oid == "" && continue
			row = _orderrow(bc, oid, entry)
			if !isnothing(symbolspec) && (row.symbol != symbolspec)
				continue
			end
			if !isnothing(orderlinkspec)
				row.orderLinkId != orderlinkspec && continue
			else
				!startswith(row.orderLinkId, ROBOT_ORDER_PREFIX) && continue
			end
			push!(out, row)
		end
	end
	if isnothing(orderid) && isnothing(symbol)
		lock(_openorders_cache_lock) do
			_openorders_cache[] = copy(out)
			_openorders_cache_time[] = Dates.now(Dates.UTC)
		end
	end
	_advanceicebergsequences!(bc, out)
	return out
end

"""
Query one order by id.
"""
function order(bc::KrakenFuturesCache, orderid)
	if isnothing(orderid)
		return nothing
	end
	!_hascredentials(bc) && return nothing
	rootid, state = _icebergstate(orderid)
	lookupid = isnothing(state) ? String(orderid) : String(state[:current_order_id])

	try
		response = HttpPrivateRequest(bc, "POST", "/orders/status", Dict("orderIds" => [lookupid]), "futures order status")
		orders = _tryget(response, ["orders", "elements"], Any[])
		if (orders isa AbstractVector) && !isempty(orders)
			df = emptyordersschema(bc)
			push!(df, _orderrow(bc, lookupid, Dict(first(orders))))
			return df[1, :]
		end
	catch err
		(verbosity >= 1) && @warn "futures order lookup failed: $(err)"
	end
	return nothing
end

"""
Cancel one open order.
"""
function cancelorder(bc::KrakenFuturesCache, symbol, orderid)
	_ = symbol
	if isnothing(orderid) || !_hascredentials(bc)
		return nothing
	end
	rootid, state = _icebergstate(orderid)
	lookupid = isnothing(state) ? String(orderid) : String(state[:current_order_id])
	try
		response = HttpPrivateRequest(bc, "POST", "/cancelorder", Dict("order_id" => lookupid), "futures cancel order")
		if haskey(response, "result")
			_invalidate_openorders_cache!()
			!isnothing(rootid) && _deleteicebergstate!(String(rootid))
			return String(orderid)
		end
	catch err
		(verbosity >= 1) && @warn "futures cancel order failed: $(err)"
	end
	return nothing
end

"""
Extract order id from mixed response payloads.
"""
function _extractorderid(response::Dict)
	if haskey(response, "order_id")
		return String(response["order_id"])
	end
	if haskey(response, "sendStatus") && (response["sendStatus"] isa AbstractDict)
		ss = Dict(response["sendStatus"])
		if haskey(ss, "order_id")
			return String(ss["order_id"])
		end
	end
	if haskey(response, "result") && (response["result"] isa AbstractDict)
		result = Dict(response["result"])
		if haskey(result, "order_id")
			return String(result["order_id"])
		end
		if haskey(result, "txid")
			txids = result["txid"]
			if (txids isa AbstractVector) && !isempty(txids)
				return String(first(txids))
			end
		end
	end
	return nothing
end

"Return a post-only limit price one tick inside the spread for maker orders with omitted price."
function _makerlimitprice(syminfo::DataFrameRow, snapshot, orderside::AbstractString)
	ticksize = (syminfo.ticksize)
	side = lowercase(String(orderside))
	price = side == "buy" ? (snapshot.askprice) - ticksize : (snapshot.bidprice) + ticksize
	return price > 0f0 ? price : nothing
end

function _icebergchunkamount(amount::Real, refprice::Real, minqty::Real, max_quote)::Tuple{Float64, Bool}
	total = (amount)
	if isnothing(max_quote) || !((max_quote) > 0.0) || !((refprice) > 0.0)
		return (total, false)
	end
	if total * (refprice) <= (max_quote) + 1e-9
		return (total, false)
	end
	target = (max_quote) / (refprice)
	chunk = min(total, max(target, (minqty)))
	return (chunk, chunk + 1e-9 < total)
end

function _icebergstate(orderid::AbstractString)
	oid = String(orderid)
	lock(_iceberg_sequence_lock) do
		if haskey(_iceberg_sequences, oid)
			return (oid, _iceberg_sequences[oid])
		end
		for (rootid, state) in _iceberg_sequences
			if get(state, :current_order_id, nothing) == oid
				return (rootid, state)
			end
		end
		return (nothing, nothing)
	end
end

function _seticebergstate!(rootid::AbstractString, state::Dict{Symbol, Any})
	lock(_iceberg_sequence_lock) do
		_iceberg_sequences[String(rootid)] = state
	end
	return nothing
end

function _deleteicebergstate!(rootid::AbstractString)
	lock(_iceberg_sequence_lock) do
		haskey(_iceberg_sequences, String(rootid)) && delete!(_iceberg_sequences, String(rootid))
	end
	return nothing
end

"""
Create one order and return a standardized named tuple.

If `price` is omitted and `maker=true`, the adapter will choose a limit price
as close as possible to the current spread while remaining post-only so the
order can qualify for maker fees.
"""
function _createorder_single!(bc::KrakenFuturesCache, symbol::String, orderside::String, basequantity::Real, price::Union{Real, Nothing}, maker::Bool=true; configside::Union{Nothing, Symbol}=nothing, execution_spec=nothing, reduceonly::Bool=false, orderLinkId::Union{Nothing, AbstractString}=nothing, venuepair::Union{Nothing, AbstractString}=nothing, adaptivepost::Union{Nothing, Bool}=nothing)
	@assert basequantity > 0.0 "createorder symbol=$(symbol) basequantity=$(basequantity) must be > 0"
	@assert isnothing(price) || (price > 0.0) "createorder symbol=$(symbol) price=$(price) must be > 0"
	@assert lowercase(orderside) in ["buy", "sell"] "createorder symbol=$(symbol) orderside=$(orderside) must be Buy or Sell"
	!_hascredentials(bc) && return nothing
	spec = isnothing(execution_spec) ? _executionorderspec(configside, orderside) : execution_spec
	spec.instrument == "futures" || error("unsupported KrakenFutures execution instrument $(spec.instrument) for symbol=$(symbol) configside=$(spec.side)")
	effective_marginleverage = spec.leverage
	_validatemarginleverage(effective_marginleverage)

	syminfo = symbolinfo(bc, symbol)
	if isnothing(syminfo)
		(verbosity >= 1) && @warn "no instrument info for $(symbol)"
		return nothing
	end
	if !_istradablestatus(syminfo.status)
		(verbosity >= 1) && @warn "symbol $(symbol) is not tradable due to status=$(syminfo.status)"
		return nothing
	end

	pairname = isnothing(venuepair) ? _symbol2pairname(bc, symbol) : String(venuepair)
	if effective_marginleverage > 0
		limits = marginlimits(bc, symbol)
		if !marginpermitted(bc, symbol, orderside, effective_marginleverage)
			throw(ErrorException("Kraken futures leverage not permitted for symbol=$(symbol) pair=$(pairname) side=$(orderside) requested_leverage=$(effective_marginleverage)x max_buy=$(limits.maxleveragebuy)x max_sell=$(limits.maxleveragesell)x status=$(syminfo.status)"))
		end
	end
	adaptivepost = maker && (isnothing(adaptivepost) ? isnothing(price) : adaptivepost)
	attempts = adaptivepost ? 5 : 1
	ordertype = (maker || !isnothing(price)) ? "lmt" : "mkt"
	chosenqty = (basequantity)
	effectiveprice = isnothing(price) ? nothing : (price)
	clientOrderId = isnothing(orderLinkId) ? _next_client_order_id() : String(orderLinkId)
	orderid = nothing
	firstattempt = true
	while attempts > 0
		if ordertype == "lmt"
			# Recompute against the current spread once no explicit price is left to try:
			# either none was given, or a given price was just rejected as taker and
			# `adaptivepost` asks for it to be corrected on retry instead of failing outright.
			if isnothing(effectiveprice) || (adaptivepost && !firstattempt)
				snapshot = get24h(bc, symbol)
				effectiveprice = isnothing(snapshot) ? nothing : _makerlimitprice(syminfo, snapshot, orderside)
			end
			if isnothing(effectiveprice)
				(verbosity >= 1) && @warn "failed to resolve limit price for $(symbol)"
				return nothing
			end
			norm = try
				_normalizelimitorderparams(syminfo, chosenqty, effectiveprice)
			catch err
				if err isa ArgumentError
					(verbosity >= 1) && @warn "skipping futures order because normalized params are invalid" symbol=symbol side=orderside requested_basequantity=chosenqty requested_limitprice=effectiveprice error=sprint(showerror, err)
					return nothing
				end
				rethrow(err)
			end
			chosenqty = norm.basequantity
			effectiveprice = norm.limitprice
		end

		params = Dict{String, Any}(
			"symbol" => pairname,
			"side" => lowercase(orderside),
			"size" => string(chosenqty),
			"orderType" => ordertype,
			"cliOrdId" => clientOrderId,
		)
		(ordertype == "lmt") && (params["limitPrice"] = string(effectiveprice))
		(maker && (ordertype == "lmt")) && (params["postOnly"] = "true")
		effective_marginleverage > 0 && (params["leverage"] = string(effective_marginleverage))
		reduceonly && (params["reduceOnly"] = true)

		try
			response = HttpPrivateRequest(bc, "POST", "/sendorder", params, "futures create order")
			orderid = _extractorderid(response)
			!isnothing(orderid) && break
			return nothing
		catch err
			if err isa ErrorException
				detail = string(
					"futures create order failed ",
					"symbol=", symbol,
					" pair=", pairname,
					" side=", orderside,
					" qty=", get(params, "size", "n/a"),
					" limitPrice=", get(params, "limitPrice", "n/a"),
					" leverage=", get(params, "leverage", "n/a"),
					" reduceOnly=", get(params, "reduceOnly", "n/a"),
					" orderType=", get(params, "orderType", "n/a"),
					" postOnly=", get(params, "postOnly", "n/a"),
					" error=", sprint(showerror, err),
				)
				throw(ErrorException(detail))
			end
			# If Kraken already processed a previous HTTP attempt that timed out before
			# the response arrived, the internal retry sends the same cliOrdId and
			# Kraken rejects it as duplicate. Recover by looking up the placed order.
			if _isclordidnotunique(err)
				(verbosity >= 1) && @warn "cliOrdId not unique for $(symbol); recovering existing open order" cliOrdId=clientOrderId
				existing = openorders(bc; orderLinkId=clientOrderId)
				if size(existing, 1) > 0
					row = existing[1, :]
					_upsert_openorders_cache_row!(row)
					return (
						orderid=row.orderid,
						orderLinkId=row.orderLinkId,
						symbol=row.symbol,
						side=row.side,
						baseqty=row.baseqty,
						ordertype=row.ordertype,
						timeinforce=row.timeinforce,
						limitprice=row.limitprice,
						avgprice=row.avgprice,
						executedqty=row.executedqty,
						status=row.status,
						created=row.created,
						updated=row.updated,
						rejectreason=row.rejectreason,
					)
				end
				return nothing
			end
			attempts -= 1
			if !adaptivepost || !_ispostonlyrejection(err) || (attempts <= 0)
				rethrow(err)
			end
			(verbosity >= 2) && @info "retrying futures post-only order for $(symbol) after rejection" attempts_left=attempts
		end
		firstattempt = false
	end

	isnothing(orderid) && return nothing
	_invalidate_openorders_cache!()
	created = Dates.now(Dates.UTC)
	return (
		orderid=String(orderid),
		orderLinkId=clientOrderId,
		symbol=_normalizepairsymbol(symbol),
		side=lowercase(orderside) == "buy" ? "Buy" : "Sell",
		baseqty=chosenqty,
		ordertype=isnothing(effectiveprice) ? "Market" : "Limit",
		timeinforce=(maker && !isnothing(effectiveprice)) ? "PostOnly" : "GTC",
		limitprice=isnothing(effectiveprice) ? 0f0 : (effectiveprice),
		avgprice=0f0,
		executedqty=0f0,
		status="New",
		created=created,
		updated=created,
		rejectreason="",
	)
end

function _advanceicebergsequence!(bc::KrakenFuturesCache, rootid::AbstractString; submitfn::Function=_createorder_single!)::Bool
	root, state = _icebergstate(rootid)
	isnothing(state) && return false
	remaining = (state[:remaining_baseqty])
	if remaining <= 1e-9
		_deleteicebergstate!(String(root))
		return false
	end
	chunk, split = _icebergchunkamount(remaining, state[:refprice], state[:minqty], state[:max_quote])
	next_order = submitfn(bc, state[:symbol], state[:orderside], chunk, state[:price], state[:maker]; configside=state[:configside], execution_spec=state[:execution_spec], reduceonly=state[:reduceonly], orderLinkId=state[:root_order_link_id])
	isnothing(next_order) && return false
	state[:current_order_id] = String(next_order.orderid)
	state[:remaining_baseqty] = max(0.0, remaining - chunk)
	if !(split && (state[:remaining_baseqty] > 1e-9))
		_deleteicebergstate!(String(root))
	else
		_seticebergstate!(String(root), state)
	end
	return true
end

function _advanceicebergsequences!(bc::KrakenFuturesCache, openordersdf::AbstractDataFrame; submitfn::Function=_createorder_single!)::Bool
	active = "orderid" in names(openordersdf) ? Set(String.(openordersdf[!, :orderid])) : Set{String}()
	advanced = false
	for (rootid, state) in lock(_iceberg_sequence_lock) do
		collect(_iceberg_sequences)
	end
		current = String(state[:current_order_id])
		current in active && continue
		advanced = _advanceicebergsequence!(bc, rootid; submitfn=submitfn) || advanced
	end
	return advanced
end

function createorder(bc::KrakenFuturesCache, symbol::String, orderside::String, basequantity::Real, price::Union{Real, Nothing}, maker::Bool=true; configside::Union{Nothing, Symbol}=nothing, execution_spec=nothing, reduceonly::Bool=false, venuepair::Union{Nothing, AbstractString}=nothing, adaptivepost::Union{Nothing, Bool}=nothing)
	spec = isnothing(execution_spec) ? _executionorderspec(configside, orderside) : execution_spec
	syminfo = symbolinfo(bc, symbol)
	isnothing(syminfo) && return _createorder_single!(bc, symbol, orderside, basequantity, price, maker; configside=configside, execution_spec=spec, reduceonly=reduceonly, venuepair=venuepair, adaptivepost=adaptivepost)
	refprice = isnothing(price) ? (maker ? _makerlimitprice(syminfo, get24h(bc, symbol), orderside) : get24h(bc, symbol).lastprice) : price
	minqty = max((syminfo.minbaseqty), (syminfo.minquoteqty) / max((refprice), 1e-9))
	chunk, split = _icebergchunkamount(basequantity, refprice, minqty, spec.max_quote)
	first_order = _createorder_single!(bc, symbol, orderside, chunk, price, maker; configside=configside, execution_spec=spec, reduceonly=reduceonly, venuepair=venuepair, adaptivepost=adaptivepost)
	if !isnothing(first_order) && split
		_seticebergstate!(String(first_order.orderid), Dict{Symbol, Any}(
			:current_order_id => String(first_order.orderid),
			:remaining_baseqty => max(0.0, (basequantity) - (chunk)),
			:symbol => String(symbol),
			:orderside => String(orderside),
			:configside => spec.side,
			:reduceonly => reduceonly,
			:maker => maker,
			:price => price,
			:refprice => (refprice),
			:minqty => (minqty),
			:max_quote => spec.max_quote,
			:execution_spec => spec,
			:root_order_link_id => String(first_order.orderLinkId),
		))
	end
	return first_order
end

"""
Create one close order for an existing position side.

- `positionside=:long` maps to a Sell close.
- `positionside=:short` maps to a Buy close.
"""
function closeorder(bc::KrakenFuturesCache, symbol::String, positionside::Symbol, basequantity::Real, price::Union{Real, Nothing}, maker::Bool=true; execution_spec=nothing, reduceonly::Bool=true, venuepair::Union{Nothing, AbstractString}=nothing, adaptivepost::Union{Nothing, Bool}=nothing)
	side = Symbol(lowercase(String(positionside)))
	@assert side in [:long, :short] "closeorder positionside=$(positionside) must be :long or :short"
	orderside = side == :long ? "Sell" : "Buy"
	return createorder(bc, symbol, orderside, basequantity, price, maker; configside=side, execution_spec=execution_spec, reduceonly=reduceonly, venuepair=venuepair, adaptivepost=adaptivepost)
end

_isopenstatus(status::AbstractString)::Bool = lowercase(strip(String(status))) in ("new", "partiallyfilled", "untriggered", "open")

"Upsert one close leg independent from any open leg handling."
function upsertcloseorder!(bc::KrakenFuturesCache, symbol::String, positionside::Symbol, basequantity::Real, limitprice::Union{Real, Nothing}; existing_orderid::Union{Nothing, AbstractString}=nothing, maker::Bool=true, reduceonly::Bool=true, lane::Union{Nothing, AbstractString}=nothing, pairref::Union{Nothing, XchAdapter.TradingPairRef}=nothing, adaptivepost::Union{Nothing, Bool}=nothing)
	prepared = _preparedpairinfo(bc, pairref)
	if !isnothing(prepared)
		@assert symbol == prepared.symbol "KrakenFutures prepared pair symbol mismatch: provided=$(symbol) indexed=$(prepared.symbol) pair=$(prepared.pair)"
		symbol = prepared.symbol
	end
	existing = nothing
	if !isnothing(existing_orderid)
		probe = order(bc, String(existing_orderid))
		if !isnothing(probe) && hasproperty(probe, :status) && _isopenstatus(String(probe.status))
			existing = probe
		end
	end
	if isnothing(existing)
		return closeorder(bc, symbol, positionside, basequantity, limitprice, maker; reduceonly=reduceonly, venuepair=isnothing(prepared) ? nothing : prepared.krakenpairname, adaptivepost=adaptivepost)
	end

	remaining = max(0.0, (existing.baseqty) - (existing.executedqty))
	currentlimit = hasproperty(existing, :limitprice) ? existing.limitprice : nothing
	qtychanged = remaining != basequantity
	limitchanged = (isnothing(currentlimit) && !isnothing(limitprice)) || (!isnothing(currentlimit) && isnothing(limitprice)) || (!isnothing(currentlimit) && !isnothing(limitprice) && (currentlimit != limitprice))
	if qtychanged || limitchanged
		return amendorder(bc, String(existing.symbol), String(existing.orderid); basequantity=basequantity, limitprice=limitprice)
	end
	return String(existing.orderid)
end

"Upsert one open leg independent from any close leg handling."
function upsertopenorder!(bc::KrakenFuturesCache, symbol::String, positionside::Symbol, basequantity::Real, limitprice::Union{Real, Nothing}; existing_orderid::Union{Nothing, AbstractString}=nothing, maker::Bool=true, reduceonly::Bool=false, lane::Union{Nothing, AbstractString}=nothing, pairref::Union{Nothing, XchAdapter.TradingPairRef}=nothing, adaptivepost::Union{Nothing, Bool}=nothing)
	prepared = _preparedpairinfo(bc, pairref)
	if !isnothing(prepared)
		@assert symbol == prepared.symbol "KrakenFutures prepared pair symbol mismatch: provided=$(symbol) indexed=$(prepared.symbol) pair=$(prepared.pair)"
		symbol = prepared.symbol
	end
	side = Symbol(lowercase(String(positionside)))
	@assert side in [:long, :short] "upsertopenorder! positionside=$(positionside) must be :long or :short"
	orderside = side == :long ? "Buy" : "Sell"
	existing = nothing
	if !isnothing(existing_orderid)
		probe = order(bc, String(existing_orderid))
		if !isnothing(probe) && hasproperty(probe, :status) && _isopenstatus(String(probe.status))
			existing = probe
		end
	end
	if isnothing(existing)
		return createorder(bc, symbol, orderside, basequantity, limitprice, maker; configside=side, reduceonly=reduceonly, venuepair=isnothing(prepared) ? nothing : prepared.krakenpairname, adaptivepost=adaptivepost)
	end

	remaining = max(0.0, (existing.baseqty) - (existing.executedqty))
	currentlimit = hasproperty(existing, :limitprice) ? existing.limitprice : nothing
	qtychanged = remaining != basequantity
	limitchanged = (isnothing(currentlimit) && !isnothing(limitprice)) || (!isnothing(currentlimit) && isnothing(limitprice)) || (!isnothing(currentlimit) && !isnothing(limitprice) && (currentlimit != limitprice))
	if qtychanged || limitchanged
		return amendorder(bc, String(existing.symbol), String(existing.orderid); basequantity=basequantity, limitprice=limitprice)
	end
	return String(existing.orderid)
end

"Register direct predecessor/successor sequencing at adapter layer."
function directsequence!(bc::KrakenFuturesCache, predecessor_orderid::AbstractString, successor_orderid::AbstractString)
	predecessor = order(bc, String(predecessor_orderid))
	successor = order(bc, String(successor_orderid))
	@assert !isnothing(predecessor) "directsequence! predecessor order missing predecessor_orderid=$(predecessor_orderid)"
	@assert !isnothing(successor) "directsequence! successor order missing successor_orderid=$(successor_orderid)"
	@assert String(predecessor.symbol) == String(successor.symbol) "directsequence! symbol mismatch predecessor_symbol=$(String(predecessor.symbol)) successor_symbol=$(String(successor.symbol)) predecessor_orderid=$(predecessor_orderid) successor_orderid=$(successor_orderid)"
	return (predecessor_orderid=String(predecessor_orderid), successor_orderid=String(successor_orderid), symbol=String(predecessor.symbol), acknowledged=true)
end

"""
Amend one open order by order id.

This convenience overload resolves the current symbol first and forwards to the
symbol-aware implementation so routed callers can use the same shape as the
other exchange adapters.
"""
function amendorder(bc::KrakenFuturesCache, orderid::String; basequantity::Union{Nothing, Real}=nothing, limitprice::Union{Nothing, Real}=nothing)
	current = order(bc, orderid)
	isnothing(current) && return nothing
	return amendorder(bc, String(current.symbol), orderid; basequantity=basequantity, limitprice=limitprice)
end

"""
Amend one open order.
"""
function amendorder(bc::KrakenFuturesCache, symbol::String, orderid::String; basequantity::Union{Nothing, Real}=nothing, limitprice::Union{Nothing, Real}=nothing)
	@assert isnothing(basequantity) || (basequantity > 0.0) "amendorder symbol=$(symbol) basequantity=$(basequantity) must be > 0"
	@assert isnothing(limitprice) || (limitprice > 0.0) "amendorder symbol=$(symbol) limitprice=$(limitprice) must be > 0"

	current = order(bc, orderid)
	isnothing(current) && return nothing

	qty = isnothing(basequantity) ? current.baseqty : (basequantity)
	prc = current.limitprice
	pricechanged = false
	if current.timeinforce == "PostOnly"
		snapshot = get24h(bc, symbol)
		if !isnothing(snapshot)
			prc = _makerlimitprice(symbolinfo(bc, symbol), snapshot, current.side)
			pricechanged = !isapprox((prc), (current.limitprice); atol=0.0, rtol=0.0)
		end
	elseif !isnothing(limitprice)
		prc = (limitprice)
		pricechanged = !isapprox((prc), (current.limitprice); atol=0.0, rtol=0.0)
	end
	if qty == current.baseqty && !pricechanged
		return current
	end

	try
		params = Dict{String, Any}("order_id" => orderid)
		!isnothing(basequantity) && (params["size"] = string(basequantity))
		!isnothing(limitprice) && (params["limitPrice"] = string(limitprice))
		_ = HttpPrivateRequest(bc, "POST", "/editorder", params, "futures amend order")
		_invalidate_openorders_cache!()
		amended = order(bc, orderid)
		return isnothing(amended) ? nothing : amended
	catch
	end

	cancelled = cancelorder(bc, symbol, orderid)
	isnothing(cancelled) && return nothing
	recreated = createorder(bc, symbol, current.side, qty, prc, current.timeinforce == "PostOnly")
	isnothing(recreated) && return nothing
	return (recreated..., status="Replaced", rejectreason="Replaced order")
end

"""
Return balances in normalized shape.

Parses the Kraken Futures `/accounts` response which has a nested Dict structure:
- `"cash"` account: Dict of currency => balance (free spot-style balances)
- `"flex"` account: collateral account with `availableMargin`, `initialMargin`, `currencies` fields
- `"fi_*"` accounts: per-perpetual-market margin accounts (balances tracked inside `balances` Dict)

The function aggregates cash account balances and adds flex margin info.
"""
function _balanceswithpositions(bc::KrakenFuturesCache)
	df = DataFrame(coin=AbstractString[], locked=Float32[], free=Float32[], borrowed=Float32[], accruedinterest=Float32[], position=Bool[])
	!_hascredentials(bc) && return df

	# WS balances are intentionally disabled for KrakenFutures for now.
	# Reason: live private WS balances payloads use feed-specific shapes
	# (e.g. balances_snapshot/holding maps) that are not yet aligned with the
	# normalized balance parser contract. Until parser support is completed,
	# REST account endpoints are the authoritative source for free/locked balances.

	# Check balance cache (5s TTL to avoid Kraken API rate limits)
	lock(_balance_cache_lock) do
		now = Dates.now(UTC)
		if !isnothing(_balance_cache[]) && !isnothing(_balance_cache_time[])
			if (now - _balance_cache_time[]) < BALANCE_CACHE_TTL
				(verbosity >= 3) && println("balances: returning cached result (age=$(now - _balance_cache_time[]))")
				return copy(_balance_cache[])
			end
		end
	end

	acct = account(bc)
	!(acct isa AbstractDict) && return df
	ad = Dict(acct)
	accounts = _tryget(ad, ["accounts"], Dict())
	!(accounts isa AbstractDict) && return df

	# Cash account: direct coin => balance mapping
	if haskey(accounts, "cash")
		cash = Dict(accounts["cash"])
		balmap = _tryget(cash, ["balances"], Dict())
		if balmap isa AbstractDict
			for (coin, val) in balmap
				free = _num(val, 0f0)
				free == 0f0 && continue
				push!(df, (coin=_normalizeasset(uppercase(String(coin))), locked=0f0, free=free, borrowed=0f0, accruedinterest=0f0, position=false))
			end
		end
	end

	# Flex collateral account: report aggregate USD collateral value
	if haskey(accounts, "flex")
		flex = Dict(accounts["flex"])
		available = _num(_tryget(flex, ["availableMargin", "marginEquity"], 0), 0f0)
		locked = _num(_tryget(flex, ["initialMargin", "initialMarginWithOrders"], 0), 0f0)
		total = available + locked
		if total > 0f0
			push!(df, (coin="USD", locked=locked, free=available, borrowed=0f0, accruedinterest=0f0, position=false))
		end
	end

	# Open futures positions: represent long as free base, short as borrowed base.
	# This allows Trade budget allocation logic to include derivatives exposure.
	try
		posresp = HttpPrivateRequest(bc, "GET", "/openpositions", nothing, "futures open positions")
		rawpositions = _tryget(posresp, ["openPositions", "positions", "elements", "open_positions"], Any[])
		if rawpositions isa AbstractVector
			for raw in rawpositions
				entry = Dict(raw)
				rawpair = String(_tryget(entry, ["symbol", "pair", "instrument", "market", "product_id"], ""))
				symbol = _resultkey2symbol(bc, rawpair)
				basecoin = ""
				for q in sort(_known_quotes, by=length, rev=true)
					if endswith(symbol, q) && (length(symbol) > length(q))
						basecoin = _normalizeasset(symbol[1:end-length(q)])
						break
					end
				end
				basecoin == "" && continue

				sizevalue = (_num(_tryget(entry, ["size", "qty", "positionSize", "amount", "contracts", "vol"], 0), 0f0))
				side = lowercase(String(_tryget(entry, ["side", "direction"], "")))
				islong = side in ["buy", "long"]
				isshort = side in ["sell", "short"]
				if !islong && !isshort
					islong = sizevalue > 0.0
					isshort = sizevalue < 0.0
				end
				qty = abs((sizevalue))
				qty <= 0f0 && continue

				if islong
					push!(df, (coin=basecoin, locked=0f0, free=qty, borrowed=0f0, accruedinterest=0f0, position=true))
				elseif isshort
					push!(df, (coin=basecoin, locked=0f0, free=0f0, borrowed=qty, accruedinterest=0f0, position=true))
				end
			end
		end
	catch err
		(verbosity >= 1) && @warn "futures open positions could not be included in balances" error=sprint(showerror, err)
	end

	# Cache the result for 5 seconds
	lock(_balance_cache_lock) do
		_balance_cache[] = copy(df)
		_balance_cache_time[] = Dates.now(UTC)
	end

	return df
end

"Return one Kraken Futures account snapshot using position rows parsed during the balances refresh."
function accountsnapshot(bc::KrakenFuturesCache)
	balancesdf = _balanceswithpositions(bc)
	positionsdf = DataFrame(coin=String[], long_qty=Float32[], short_qty=Float32[])
	if :position in propertynames(balancesdf)
		for row in eachrow(balancesdf)
			Bool(row.position) || continue
			push!(positionsdf, (coin=String(row.coin), long_qty=max(0f0, (row.free)), short_qty=max(0f0, (row.borrowed))))
		end
		return (balances=select(balancesdf, Not(:position)), positions=positionsdf)
	end
	return (balances=balancesdf, positions=positionsdf)
end

"Return Kraken Futures balances without internal position-row markers."
function balances(bc::KrakenFuturesCache)
	return select(_balanceswithpositions(bc), Not(:position))
end

"""
Extract first websocket data object.
"""
_firstwsdata(data) = (data isa AbstractVector ? (isempty(data) ? nothing : first(data)) : data)

"""
REST polling fallback for ticker stream.
"""
function _polltickerfallback!(channel::Channel{Dict}, bc::KrakenFuturesCache, symbol::String)
	while isopen(channel)
		snapshot = get24h(bc, symbol)
		if !isnothing(snapshot)
			put!(channel, Dict(
				"symbol" => String(snapshot.symbol),
				"askprice" => snapshot.askprice,
				"bidprice" => snapshot.bidprice,
				"lastprice" => snapshot.lastprice,
				"quotevolume24h" => snapshot.quotevolume24h,
				"pricechangepercent" => snapshot.pricechangepercent,
				"source" => "rest",
			))
		end
		sleep(2)
	end
end

"""
Subscribe to futures ticker stream, then fall back to REST polling.
"""
function ws_ticker(bc::KrakenFuturesCache, symbol::String)
	channel = Channel{Dict}(32)
	@async begin
		wsok = false
		try
			wssymbol = _symbol2pairname(bc, symbol)
			subscribe = Dict("event" => "subscribe", "feed" => "ticker", "product_ids" => [wssymbol])
			WebSockets.open(KRAKEN_FUTURES_WS_PUBLIC) do ws
				wsok = true
				WebSockets.send(ws, JSON.json(subscribe))
				while isopen(ws) && isopen(channel)
					msgraw = WebSockets.receive(ws)
					!(msgraw isa String) && continue
					msg = JSON.parse(msgraw; dicttype=Dict{String, Any})
					if get(msg, "feed", "") == "ticker"
						p = Dict(msg)
						wskey = String(_tryget(p, ["product_id", "symbol"], wssymbol))
						symbol = _resultkey2symbol(bc, wskey)
						setmarketdataheartbeat!(bc, symbol, Dates.now(Dates.UTC))
						put!(channel, Dict(
							"symbol" => symbol,
							"askprice" => _num(_tryget(p, ["ask", "askPrice"], 0), 0f0),
							"bidprice" => _num(_tryget(p, ["bid", "bidPrice"], 0), 0f0),
							"lastprice" => _num(_tryget(p, ["last", "lastPrice", "markPrice"], 0), 0f0),
							"source" => "ws",
						))
					end
				end
			end
		catch err
			(verbosity >= 1) && @warn "KrakenFutures ws_ticker failed for $(symbol): $(err)"
		end

		if isopen(channel)
			!wsok && (verbosity >= 2) && @info "ws_ticker fallback to REST polling for $(symbol)"
			try
				_polltickerfallback!(channel, bc, symbol)
			catch err
				(verbosity >= 1) && @warn "ticker REST fallback failed for $(symbol): $(err)"
			end
		end
		isopen(channel) && close(channel)
	end
	return channel
end

"""
REST polling fallback for kline stream.
"""
function _pollklinefallback!(channel::Channel{Dict}, bc::KrakenFuturesCache, symbol::String, interval::String)
	while isopen(channel)
		nowdt = Dates.now(Dates.UTC)
		startdt = nowdt - Dates.Minute(5 * _interval2minutes[interval])
		klines = getklines(bc, symbol; startDateTime=startdt, endDateTime=nowdt, interval=interval)
		if size(klines, 1) > 0
			lastrow = klines[end, :]
			put!(channel, Dict(
				"symbol" => _normalizepairsymbol(symbol),
				"opentime" => lastrow.opentime,
				"open" => lastrow.open,
				"high" => lastrow.high,
				"low" => lastrow.low,
				"close" => lastrow.close,
				"basevolume" => lastrow.basevolume,
				"source" => "rest",
			))
		end
		sleep(2)
	end
end

"""
Subscribe to futures candle stream, then fall back to REST polling.
"""
function ws_kline(bc::KrakenFuturesCache, symbol::String, interval::String="1m")
	@assert interval in keys(_interval2minutes) "unknown interval=$(interval)"
	channel = Channel{Dict}(32)
	@async begin
		wsok = false
		try
			wssymbol = _symbol2pairname(bc, symbol)
			subscribe = Dict("event" => "subscribe", "feed" => "candles", "product_ids" => [wssymbol], "interval" => _interval2minutes[interval])
			WebSockets.open(KRAKEN_FUTURES_WS_PUBLIC) do ws
				wsok = true
				WebSockets.send(ws, JSON.json(subscribe))
				while isopen(ws) && isopen(channel)
					msgraw = WebSockets.receive(ws)
					!(msgraw isa String) && continue
					msg = JSON.parse(msgraw; dicttype=Dict{String, Any})
					if get(msg, "feed", "") == "candles"
						p = Dict(msg)
						wskey = String(_tryget(p, ["product_id", "symbol"], wssymbol))
						symbol = _resultkey2symbol(bc, wskey)
						candle = (
							opentime=_todatetime(_tryget(p, ["time", "timestamp"], Dates.now(Dates.UTC))),
							open=_num(_tryget(p, ["open"], 0), 0f0),
							high=_num(_tryget(p, ["high"], 0), 0f0),
							low=_num(_tryget(p, ["low"], 0), 0f0),
							close=_num(_tryget(p, ["close"], 0), 0f0),
							basevolume=_num(_tryget(p, ["volume"], 0), 0f0),
						)
						_recordwskline!(symbol, interval, candle)
						setmarketdataheartbeat!(bc, symbol, Dates.now(Dates.UTC))
						put!(channel, Dict(
							"symbol" => symbol,
							"opentime" => candle.opentime,
							"open" => candle.open,
							"high" => candle.high,
							"low" => candle.low,
							"close" => candle.close,
							"basevolume" => candle.basevolume,
							"source" => "ws",
						))
					end
				end
			end
		catch err
			(verbosity >= 1) && @warn "KrakenFutures ws_kline failed for $(symbol): $(err)"
		end

		if isopen(channel)
			!wsok && (verbosity >= 2) && @info "ws_kline fallback to REST polling for $(symbol)"
			try
				_pollklinefallback!(channel, bc, symbol, interval)
			catch err
				(verbosity >= 1) && @warn "kline REST fallback failed for $(symbol): $(err)"
			end
		end
		isopen(channel) && close(channel)
	end
	return channel
end

"""
Sign websocket challenge for private futures subscriptions.
"""
function _wssignedchallenge(secret::String, challenge::String)::String
	decoded = try
		Base64.base64decode(secret)
	catch
		Vector{UInt8}(secret)
	end
	challenge_digest = SHA.sha256(challenge)
	return Base64.base64encode(_hmac(decoded, challenge_digest, SHA.sha512, 128))
end

"""
Convert websocket payload to text when possible.
"""
function _wsraw2text(msgraw)
	if msgraw isa String
		return msgraw
	elseif msgraw isa AbstractVector{UInt8}
		return String(Vector{UInt8}(msgraw))
	end
	return nothing
end

function _newprivatechannel()
	return Channel{Dict}(128)
end

function _privateorderschannel!()
	ch = _ws_private_orders_channel[]
	if isnothing(ch) || !isopen(ch)
		ch = _newprivatechannel()
		_ws_private_orders_channel[] = ch
	end
	return ch
end

function _privatebalanceschannel!()
	ch = _ws_private_balances_channel[]
	if isnothing(ch) || !isopen(ch)
		ch = _newprivatechannel()
		_ws_private_balances_channel[] = ch
	end
	return ch
end

function _privatereadcooldownremainingseconds()::Float64
	lock(_private_rl_lock) do
		nowdt = Dates.now(Dates.UTC)
		until = _private_rl_cooldown_until[]
		if isnothing(until) || (nowdt >= until)
			return 0.0
		end
		return max(0.0, Dates.value(until - nowdt) / 1000)
	end
end

function _wsreconnectbackoffseconds(failure_streak::Int)::Float64
	streak = max(1, failure_streak)
	expwait = _ws_private_backoff_base_seconds * (2.0 ^ (streak - 1))
	basewait = max(Dates.value(_ws_private_min_reconnect_interval) / 1000, min(_ws_private_backoff_cap_seconds, expwait))
	jitter = ((mod(time_ns(), 1_000_000_000)) / 1_000_000_000) * _ws_private_backoff_jitter_seconds
	return basewait + jitter
end

function _run_private_ws_worker!(bc::KrakenFuturesCache, order_channel::Channel{Dict}, balance_channel::Channel{Dict})
	lastordersnapshot = ""
	lastbalancesnapshot = ""
	failure_streak = 0
	next_reconnect_at = Dates.now(Dates.UTC)
	while isopen(order_channel) || isopen(balance_channel)
		nowdt = Dates.now(Dates.UTC)
		if nowdt < next_reconnect_at
			sleep(max(0.1, Dates.value(next_reconnect_at - nowdt) / 1000))
			continue
		end
		if !_hascredentials(bc)
			sleep(1)
			continue
		end
		cooldown_s = _privatereadcooldownremainingseconds()
		if cooldown_s > 0
			sleep(min(cooldown_s, 5.0))
			continue
		end
		try
			failure_streak = 0
			next_reconnect_at = Dates.now(Dates.UTC) + _ws_private_min_reconnect_interval
			WebSockets.open(KRAKEN_FUTURES_WS_PRIVATE) do ws
				connection_started = Dates.now(Dates.UTC)
				orders_active = false
				WebSockets.send(ws, JSON.json(Dict("event" => "challenge", "api_key" => bc.publickey)))
				challraw = WebSockets.receive(ws)
				challtxt = _wsraw2text(challraw)
				challenge = nothing
				if !isnothing(challtxt)
					chall = JSON.parse(challtxt; dicttype=Dict{String, Any})
					challenge = haskey(chall, "message") ? String(chall["message"]) : nothing
				end
				isnothing(challenge) && throw(ErrorException("missing websocket challenge"))

				WebSockets.send(ws, JSON.json(Dict(
					"event" => "subscribe",
					"feed" => "open_orders",
					"api_key" => bc.publickey,
					"original_challenge" => challenge,
					"signed_challenge" => _wssignedchallenge(bc.secretkey, challenge),
				)))

				while isopen(ws) && (isopen(order_channel) || isopen(balance_channel))
					msgraw = WebSockets.receive(ws)
					msgtxt = _wsraw2text(msgraw)
					isnothing(msgtxt) && continue
					msg = try
						JSON.parse(msgtxt; dicttype=Dict{String, Any})
					catch
						continue
					end
					feed = String(get(msg, "feed", ""))
					if feed in ["heartbeat", "alive"]
						_touch_ws_orders_heartbeat!()
						_touch_ws_balances_heartbeat!()
					end
					if feed == "open_orders"
						rawdata = get(msg, "orders", Any[])
						df = _ws_orders_df_from_payload(bc, rawdata)
						if size(df, 1) > 0
							_update_ws_orders_snapshot!(df)
							_advanceicebergsequences!(bc, df)
						else
							_touch_ws_orders_heartbeat!()
						end
						orders_active = true
						isopen(order_channel) && put!(order_channel, Dict("topic" => "open_orders", "source" => "ws", "data" => rawdata))
					end
					nowdt = Dates.now(Dates.UTC)
					if (nowdt - connection_started) > _ws_private_subscribe_ack_timeout
						if !orders_active
							throw(ErrorException("private websocket channel activation timeout orders_active=$(orders_active)"))
						end
					end
				end
			end
		catch err
			(verbosity >= 1) && @warn "KrakenFutures private websocket worker failed: $(err)"
			failure_streak += 1
			next_reconnect_at = Dates.now(Dates.UTC) + Dates.Millisecond(round(Int, 1000 * _wsreconnectbackoffseconds(failure_streak)))
			cooldown_s = _privatereadcooldownremainingseconds()
			if isopen(order_channel)
				try
					if cooldown_s <= 0
						oo = openorders(bc)
						_update_ws_orders_snapshot!(oo)
						_advanceicebergsequences!(bc, oo)
						snapshot = string(hash(oo))
						if snapshot != lastordersnapshot
							put!(order_channel, Dict("topic" => "order", "source" => "rest", "data" => oo))
							lastordersnapshot = snapshot
						end
					end
				catch fallback_err
					(verbosity >= 1) && @warn "KrakenFutures private worker order REST fallback failed: $(fallback_err)"
				end
			end
			if isopen(balance_channel)
				try
					if cooldown_s <= 0
						b = balances(bc)
						_update_ws_balances_snapshot!(b)
						snapshot = string(hash(b))
						if snapshot != lastbalancesnapshot
							put!(balance_channel, Dict("topic" => "balances", "source" => "rest", "data" => b))
							lastbalancesnapshot = snapshot
						end
					end
				catch fallback_err
					(verbosity >= 1) && @warn "KrakenFutures private worker balance REST fallback failed: $(fallback_err)"
				end
			end
			sleep(min(_wsreconnectbackoffseconds(failure_streak), 5.0))
		end
	end
	return nothing
end

function _ensure_private_ws_worker!(bc::KrakenFuturesCache)
	lock(_ws_private_stream_lock) do
		order_channel = _privateorderschannel!()
		balance_channel = _privatebalanceschannel!()
		if !_ws_private_worker_running[]
			_ws_private_worker_running[] = true
			@async begin
				try
					_run_private_ws_worker!(bc, order_channel, balance_channel)
				finally
					_ws_private_worker_running[] = false
				end
			end
		end
		return order_channel, balance_channel
	end
end

"""
REST polling fallback for order updates.
"""
function _pollordersfallback!(channel::Channel{Dict}, bc::KrakenFuturesCache)
	lastsnapshot = ""
	while isopen(channel)
		oo = openorders(bc)
		_update_ws_orders_snapshot!(oo)
		_advanceicebergsequences!(bc, oo)
		snapshot = string(hash(oo))
		if snapshot != lastsnapshot
			put!(channel, Dict("topic" => "order", "source" => "rest", "data" => oo))
			lastsnapshot = snapshot
		end
		sleep(2)
	end
end

"""
Subscribe to private order updates via websocket, then fall back to REST polling.
"""
function ws_orders(bc::KrakenFuturesCache)
	if _hascredentials(bc)
		order_channel, _ = _ensure_private_ws_worker!(bc)
		return order_channel
	end
	channel = Channel{Dict}(32)
	@async begin
		(verbosity >= 2) && @info "ws_orders fallback to REST polling"
		try
			_pollordersfallback!(channel, bc)
		catch err
			(verbosity >= 1) && @warn "order REST fallback failed: $(err)"
		end
		isopen(channel) && close(channel)
	end
	return channel
end

function _pollbalancesfallback!(channel::Channel{Dict}, bc::KrakenFuturesCache)
	lastsnapshot = ""
	while isopen(channel)
		b = balances(bc)
		_update_ws_balances_snapshot!(b)
		snapshot = string(hash(b))
		if snapshot != lastsnapshot
			put!(channel, Dict("topic" => "balances", "source" => "rest", "data" => b))
			lastsnapshot = snapshot
		end
		sleep(2)
	end
end

"""
Return balance updates via REST polling.

Websocket balances are intentionally disabled for KrakenFutures until private WS
balances payload parsing is aligned with live exchange payloads.
"""
function ws_balances(bc::KrakenFuturesCache)
	channel = Channel{Dict}(32)
	@async begin
		(verbosity >= 2) && @info "ws_balances uses REST polling; KrakenFutures WS balances are disabled"
		try
			_pollbalancesfallback!(channel, bc)
		catch err
			(verbosity >= 1) && @warn "balance REST fallback failed: $(err)"
		end
		isopen(channel) && close(channel)
	end
	return channel
end

"""
Filter dictionary-like rows by regex over the provided key.
"""
function filterOnRegex(matcher, withDictArr; withKey="symbol")
	regex = Regex(matcher)
	return filter(x -> (haskey(x, withKey) && !isnothing(match(regex, string(x[withKey])))), withDictArr)
end

end
