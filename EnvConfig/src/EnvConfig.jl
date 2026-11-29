"""
Provides

- supported bases
- canned train, eval, test data
- authorization to Binance
- test and production mode

"""
module EnvConfig
using Logging, Dates, Pkg
import JSON, JDF, Arrow, DataFrames, CategoricalArrays
export test, production, training, now, timestr, AbstractConfiguration, configuration, configurationid, readconfigurations!, tablepath, tableexists, dfformat, setdfformat!, coinspath, setcoinspath!, coinfolderpath, coinfile, setdebugpath, tradingfolder, pairquote, setpairquote!, neuralnetspath, neuralnetfile

"""
verbosity =
- 0: suppress all output if not an error
- 1: log warnings
- 2: load and save messages are reported
- 3: print debug info, e.g. number of steps in rowix
"""
verbosity = 1

@enum Mode test production training
pairquote = "USDT"
datetimeformat = "yymmdd HH:MM"
timezone = "Europe/Amsterdam"
symbolseperator = "_"  # symbol seperator
bases = String[]
trainingbases = String[]

"""
`:rangeid` encodes `liquidityrangeid + subrangeindex`: `liquidityrangeid` is a
multiple of `RANGEID_SUBRANGE_SPAN` reserved for one liquidity range (Classify
mints one per contiguous, sufficiently liquid OHLCV window), while
`subrangeindex in 1:RANGEID_SUBRANGE_SPAN-1` identifies one train/eval/test
subrange within it (TSM recovers the owning liquidity range via
`fld(rangeid, RANGEID_SUBRANGE_SPAN) * RANGEID_SUBRANGE_SPAN`).
"""
const RANGEID_SUBRANGE_SPAN = UInt32(10_000)

function setpairquote!(quotecoin::AbstractString)
    global pairquote = uppercase(String(quotecoin))
    return pairquote
end


function checkfolders(doverbose, dodebug)
    # ----------------------------
    # Output helpers
    # ----------------------------
    function info(msg)
        doverbose && println("ℹ️  ", msg)
    end

    function debug(msg)
        dodebug && println("🐞 ", msg)
    end

    function fail(msg)
        println(stderr, "\n❌ ENVIRONMENT CHECK FAILED\n")
        println(stderr, msg)
        println(stderr)
        exit(1)
    end

    # ----------------------------
    # Checks start here
    # ----------------------------
    debug("ARGS = $(ARGS)")
    info("Running environment preflight check")

    # --- Check ONEDRIVE_ROOT ---
    root = get(ENV, "ONEDRIVE_ROOT", nothing)

    root === nothing && fail("""
    ONEDRIVE_ROOT is not set.

    This project requires access to a locally synced OneDrive folder.

    SETUP INSTRUCTIONS:

    Windows (PowerShell, run once):
    setx ONEDRIVE_ROOT "%UserProfile%\\OneDrive"

    macOS (Terminal):
    echo 'export ONEDRIVE_ROOT="\$HOME/OneDrive"' >> ~/.zprofile
    launchctl setenv ONEDRIVE_ROOT "\$HOME/OneDrive"

    Restart your terminal / VS Code / Julia afterward.
    """)

    debug("ONEDRIVE_ROOT = $root")
    info("ONEDRIVE_ROOT is set")

    # --- Validate path ---
    isdir(root) || fail("""
    ONEDRIVE_ROOT is set but does not exist or is not a directory:

    $root

    Check that:
    - OneDrive is installed and synced
    - The path is correct
    - Files are available locally (not online‑only placeholders)
    """)

    info("ONEDRIVE_ROOT directory exists")

    # --- Access test ---
    try
        files = readdir(root)
        debug("Found $(length(files)) entries in ONEDRIVE_ROOT")
    catch e
        fail("""
    Cannot read contents of ONEDRIVE_ROOT:

    $root

    Error:
    $e
    """)
    end

    info("ONEDRIVE_ROOT is readable")

    # --- Optional: required subdirectories ---
    required_subdirs = [
        "crypto", "crypto/exchanges"
    ]

    missing = String[]
    for d in required_subdirs
        p = joinpath(root, d)
        isdir(p) || push!(missing, p)
    end

    if !isempty(missing)
        fail("""
    Required project directories are missing:

    $(join("  - " .* missing, "\n"))
    """)
    end

    info("Required project directories present")

    # ----------------------------
    # Success
    # ----------------------------
    dodebug && println("\n✅ Environment check passed (debug mode)")
    doverbose && !dodebug && println("✅ Environment check passed")
    return root
end

# tradingfolder = normpath(joinpath(checkfolders(verbosity > 1, verbosity > 2), "crypto")) # OneDrive folder
tradingfolder = normpath(joinpath(homedir(), "crypto")) # local folder
if !isdir(tradingfolder)
    @error "missing crypto folder $tradingfolder"
end
if !isdir(tradingfolder)
    @warn "tradingfolder=$tradingfolder is not an existing folder - now creating it"
    mkpath(tradingfolder)
    @assert isdir(tradingfolder)  "cannot create $tradingfolder"
end
authpath = joinpath(tradingfolder, "exchanges")  # ".catalyst/data/exchanges/bybit/"
if !isdir(tradingfolder)
    @error "missing auth folder $authpath"
end
datafolder = "EnvConfig is not initialized"
configmode = production
authorization = nothing
# TODO file path checks to be added

struct Authentication
    name::String
    key::String
    secret::String
    exchange::Union{Nothing, String}
    purpose::Union{Nothing, String}
    websocket::Union{Nothing, String}
    resturl::Union{Nothing, String}
    derivatives::Union{Nothing, String}
    charts::Union{Nothing, String}

    function Authentication(name::Union{Nothing, AbstractString}=nothing; exchange::Union{Nothing, AbstractString}=nothing, purpose::Union{Nothing, AbstractString}=nothing)
        # Prefer unified auth.json in all modes; keep authtest.json only as legacy fallback.
        filename = normpath(joinpath(authpath, "auth.json"))
        if !isfile(filename) && (configmode == test)
            filename = normpath(joinpath(authpath, "authtest.json"))
        end
        authroot = open(filename, "r") do f
            JSON.parse(read(f, String); dicttype=Dict{String, Any})
        end
        entries, default_exchange = _authentries(authroot)
        @assert length(entries) > 0 "no valid auth entries found in $filename"

        requested_exchange = isnothing(exchange) ? default_exchange : _normalizeauthexchange(String(exchange))
        explicit_requested_purpose = !isnothing(purpose)
        use_purpose_filter = explicit_requested_purpose || any(haskey(entry, "purpose") for entry in entries)
        requested_purpose = isnothing(purpose) ? (use_purpose_filter ? _defaultauthpurpose() : nothing) : _normalizeauthpurpose(String(purpose))

        selected = nothing
        if !isnothing(name)
            selectedname = String(name)
            selectedix = findfirst(entry -> lowercase(String(entry["name"])) == lowercase(selectedname), entries)
            if isnothing(selectedix)
                available = [String(entry["name"]) for entry in entries]
                error("authentication tuple name=$selectedname not found in $filename. available=$available")
            end
            selected = entries[selectedix]
        else
            candidates = copy(entries)
            if !isnothing(requested_exchange)
                candidates = filter(entry -> _entryexchange(entry) == requested_exchange, candidates)
                if isempty(candidates)
                    error("no authentication tuple found for exchange=$(requested_exchange) in $filename. Ensure each auth tuple has exchange set.")
                end
            end
            if !isnothing(requested_purpose)
                purposecandidates = filter(entry -> _entrypurpose(entry) == requested_purpose, candidates)
                if isempty(purposecandidates)
                    if explicit_requested_purpose
                        error("no authentication tuple found for purpose=$(requested_purpose)" * (isnothing(requested_exchange) ? "" : " and exchange=$(requested_exchange)") * " in $filename")
                    end
                else
                    candidates = purposecandidates
                end
            end
            if length(candidates) > 1
                avail = [String(entry["name"]) for entry in candidates]
                error("multiple authentication tuples match requested filters" * (isnothing(requested_exchange) ? "" : " exchange=$(requested_exchange)") * (isnothing(requested_purpose) ? "" : " purpose=$(requested_purpose)") * " in $filename. available=$avail")
            end
            selected = candidates[1]
        end

        selectedname = String(selected["name"])
        @assert haskey(selected, "key") && haskey(selected, "secret") "selected auth entry $(selectedname) is missing key/secret"
        selectedexchange = _entryexchange(selected)
        if !isnothing(requested_exchange)
            if isnothing(selectedexchange)
                error("selected auth entry $(selectedname) is missing required \"exchange\" field in $filename")
            elseif selectedexchange != requested_exchange
                error("selected auth entry $(selectedname) has exchange=$(selectedexchange), but exchange=$(requested_exchange) was requested")
            end
        end
        selectedpurpose = _entrypurpose(selected)
        if explicit_requested_purpose
            if isnothing(selectedpurpose)
                error("selected auth entry $(selectedname) is missing required \"purpose\" field in $filename")
            elseif selectedpurpose != requested_purpose
                error("selected auth entry $(selectedname) has purpose=$(selectedpurpose), but purpose=$(requested_purpose) was requested")
            end
        end

        selectedwebsocket = haskey(selected, "websocket") ? String(selected["websocket"]) : nothing
        selectedresturl = haskey(selected, "resturl") ? String(selected["resturl"]) : nothing
        selectedderivatives = haskey(selected, "derivatives") ? String(selected["derivatives"]) : nothing
        selectedcharts = haskey(selected, "charts") ? String(selected["charts"]) : nothing

        new(String(selected["name"]), String(selected["key"]), String(selected["secret"]), selectedexchange, selectedpurpose, selectedwebsocket, selectedresturl, selectedderivatives, selectedcharts)
    end
end

"""
Set global authorization credentials by tuple name from the auth file.
If `name` is `nothing`, the tuple for the default exchange is selected.
If `exchange` is provided, selection is restricted to matching auth tuples.
"""
function setauthorization!(name::Union{Nothing, AbstractString}=nothing; exchange::Union{Nothing, AbstractString}=nothing, purpose::Union{Nothing, AbstractString}=nothing)
    global authorization
    authorization = Authentication(name; exchange=exchange, purpose=purpose)
    return authorization
end

const _supported_auth_exchanges = Set(["KrakenSpot", "KrakenFutures"])
const _supported_auth_purposes = Set(["trading", "testing"])

function _defaultauthpurpose()::Union{Nothing, String}
    return configmode == test ? "testing" : "trading"
end

function _normalizeauthpurpose(purpose::AbstractString)::String
    p = lowercase(strip(String(purpose)))
    for supported in _supported_auth_purposes
        if p == supported
            return supported
        end
    end
    error("unsupported auth purpose=$(purpose), supported=[trading, testing]")
end

function _normalizeauthexchange(exchange::AbstractString)::String
    ex = strip(String(exchange))
    for supported in _supported_auth_exchanges
        if lowercase(ex) == lowercase(supported)
            return supported
        end
    end
    error("unsupported auth exchange=$(exchange), supported=[KrakenSpot, KrakenFutures]")
end

function _entryexchange(entry::Dict)::Union{Nothing, String}
    if haskey(entry, "exchange")
        return _normalizeauthexchange(String(entry["exchange"]))
    end
    if haskey(entry, "type")
        t = lowercase(strip(String(entry["type"])))
        if t == "spot"
            return "KrakenSpot"
        elseif t == "futures"
            return "KrakenFutures"
        end
    end
    return nothing
end

function _entrypurpose(entry::Dict)::Union{Nothing, String}
    haskey(entry, "purpose") || return nothing
    return _normalizeauthpurpose(String(entry["purpose"]))
end

"""
Parse auth root dictionary and return `(entries, defaultname)`.

Supports both legacy and extended formats:
- legacy: single top-level `name/key/secret`
- extended: top-level `default` (exchange) + `credentials` (vector or dict)
"""
function _authentries(authroot::Dict)
    entries = Dict[]
    default_exchange = nothing
    if haskey(authroot, "default")
        default_exchange = _normalizeauthexchange(String(authroot["default"]))
    end

    if haskey(authroot, "credentials")
        credentials = authroot["credentials"]
        if credentials isa AbstractVector
            for raw in credentials
                if raw isa AbstractDict
                    entry = Dict(raw)
                    haskey(entry, "name") || continue
                    haskey(entry, "key") || continue
                    haskey(entry, "secret") || continue
                    push!(entries, entry)
                end
            end
        elseif credentials isa AbstractDict
            for (tuple_name, raw) in Dict(credentials)
                if raw isa AbstractDict
                    entry = Dict(raw)
                    if !haskey(entry, "name")
                        entry["name"] = String(tuple_name)
                    end
                    haskey(entry, "key") || continue
                    haskey(entry, "secret") || continue
                    push!(entries, entry)
                end
            end
        end
    end

    if length(entries) == 0
        # Legacy single-entry format: {"name":...,"key":...,"secret":...}
        if haskey(authroot, "name") && haskey(authroot, "key") && haskey(authroot, "secret")
            push!(entries, Dict(
                "name" => authroot["name"],
                "key" => authroot["key"],
                "secret" => authroot["secret"],
            ))
        else
            # Alternative extended format: top-level map of tuples
            for (tuple_name, raw) in authroot
                if raw isa AbstractDict
                    entry = Dict(raw)
                    haskey(entry, "key") || continue
                    haskey(entry, "secret") || continue
                    if !haskey(entry, "name")
                        entry["name"] = String(tuple_name)
                    end
                    push!(entries, entry)
                end
            end
        end
    end

    return entries, default_exchange
end

"""
Returns list of authentication tuple names found in the active auth file.
"""
function authenticationnames()::Vector{String}
    filename = configmode != test ? normpath(joinpath(authpath, "auth.json")) : normpath(joinpath(authpath, "authtest.json"))
    authroot = open(filename, "r") do f
        JSON.parse(read(f, String); dicttype=Dict{String, Any})
    end
    entries, _ = _authentries(authroot)
    return [String(entry["name"]) for entry in entries]
end

timestr(dt) = isnothing(dt) ? "nodatetime" : Dates.format(dt, EnvConfig.datetimeformat)
now() = Dates.format(Dates.now(), EnvConfig.datetimeformat)

"returns string with timestamp and current git instance to reproduce the used source"
runid() = Dates.format(Dates.now(), "yy-mm-dd_HH-MM-SS") * "_gitSHA-" * read(`git log -n 1 --pretty=format:"%H"`, String)

logfilesfolder = "logs"
debugfilesfolder = "debug"
coinsfolder = "Bybit"
# defaultlogfilespath = normpath(joinpath(tradingfolder, logfilesfolder))
defaultlogfilespath = normpath(joinpath(homedir(), "crypto", logfilesfolder))
defaultdebugfilespath = normpath(joinpath(homedir(), "crypto", debugfilesfolder))
defaultcoinspath = normpath(joinpath(dirname(defaultlogfilespath), coinsfolder))
activecoinspath = defaultcoinspath
logfilespath = defaultlogfilespath
function neuralnetspath()
    path = normpath(joinpath(dirname(defaultlogfilespath), "neuralnets"))
    isdir(path) || mkpath(path)
    return path
end
neuralnetfile(fileprefix::AbstractString) = joinpath(neuralnetspath(), splitext(String(fileprefix))[1] * ".bson")

"""
Return the root folder of named classifier artifacts. Test mode classifiers are debug data and
therefore live under `~/crypto/debug/classifiers`, all others under `~/crypto/classifiers`.
"""
function classifierspath()::String
    root = configmode == test ? defaultdebugfilespath : dirname(defaultlogfilespath)
    path = normpath(joinpath(root, "classifiers"))
    isdir(path) || mkpath(path)
    return path
end

"Return (and create) the artifact folder of the classifier named `classifiername`."
function classifierfolder(classifiername::AbstractString)::String
    path = normpath(joinpath(classifierspath(), String(classifiername)))
    isdir(path) || mkpath(path)
    return path
end

function _setbasepath!(basepath::AbstractString, folder)
    global logfilespath
    if isnothing(folder) || (folder == "")
        logfilespath = normpath(basepath)
    else
        logfilespath = normpath(joinpath(basepath, folder))
    end
    return mkpath(logfilespath)
end

"extends the log path with folder or resets to default if folder=`nothing`"
function setlogpath(folder=nothing)
    return _setbasepath!(defaultlogfilespath, folder)
end

"extends the debug path with folder or resets to default debug root if folder=`nothing`"
function setdebugpath(folder=nothing)
    return _setbasepath!(defaultdebugfilespath, folder)
end

"""
    setcoinspath!(folder::AbstractString="Bybit")

Set the per-coin data root under ~/crypto. Defaults to Bybit; exchange adapters
select their own exchange folder during initialization.
"""
function setcoinspath!(folder::AbstractString=coinsfolder)
    global activecoinspath
    cleaned = strip(String(folder))
    @assert cleaned != "" "coin folder must not be empty"
    activecoinspath = normpath(joinpath(dirname(defaultlogfilespath), cleaned))
    isdir(activecoinspath) || mkpath(activecoinspath)
    return activecoinspath
end

"Returns the full path including filename of the given filename connected with the current log file path"
logpath(file) = normpath(joinpath(logfilespath, file))
logsubfolder() = splitpath(logfilespath)[end] == logfilesfolder ? "" : splitpath(logfilespath)[end]
logfolder() = logfilespath

const defaultdfformat = Ref{Symbol}(:arrow)

"Return the preferred default storage format for `savedf` / `readdf`."
dfformat() = defaultdfformat[]

"Set the preferred default storage format for `savedf` / `readdf`."
function setdfformat!(format::Symbol)
    @assert format in (:jdf, :arrow) "format=$(format) must be :jdf or :arrow"
    defaultdfformat[] = format
    return format
end

"Return the file extension for a supported table storage format."
function _table_extension(format::Symbol)::String
    if format == :jdf
        return ".jdf"
    elseif format == :arrow
        return ".arrow"
    end
    throw(ArgumentError("unsupported table format=$(format); expected :jdf or :arrow"))
end

"Normalize a table filename to the requested on-disk format."
function _table_filename(filename::AbstractString, format::Symbol)::String
    base, ext = splitext(filename)
    lowered = lowercase(ext)
    expected = _table_extension(format)
    return lowered == expected ? filename : (isempty(lowered) ? filename * expected : base * expected)
end

const _legacy_table_layout = Dict(
    "results" => joinpath("results", "all"),
    "features" => joinpath("features", "all"),
    "targets" => joinpath("targets", "all"),
    "predictions" => joinpath("predictions", "all"),
    "maxpredictions" => joinpath("predictions", "maxpredictions"),
    "gains" => joinpath("trades", "gains_all"),
    "distances" => joinpath("trades", "distances"),
    "lstm_gains" => joinpath("trades", "lstm_gains_all"),
    "lstm_transaction_pairs" => joinpath("trades", "lstm_transaction_pairs_all"),
)
const _modern_table_layout = Dict(v => k for (k, v) in _legacy_table_layout)

"Return the preferred modern/legacy storage stems to try for one logical artifact."
function _table_stems(filename::AbstractString)
    normalized = replace(normpath(String(filename)), '\\' => '/')
    base, _ = splitext(normalized)
    primary = get(_legacy_table_layout, base, base)
    stems = [primary]
    if haskey(_legacy_table_layout, base)
        push!(stems, base)
    elseif haskey(_modern_table_layout, base)
        push!(stems, _modern_table_layout[base])
    end
    return unique(stems)
end

"Return the full path for a stored table in the requested format. With `format=:auto`, return the first existing candidate path or the preferred default candidate when none exists yet."
function tablepath(filename::AbstractString; folderpath=logfolder(), format::Symbol=:jdf, preferred::Symbol=dfformat())
    if format == :auto
        candidates::Vector{String} = _table_candidates(filename; preferred=preferred)
        for candidate::String in candidates
            candidate_format = endswith(lowercase(candidate), ".arrow") ? :arrow : :jdf
            filepath = normpath(joinpath(folderpath, candidate))
            if _table_storage_exists(filepath, candidate_format)
                return filepath
            end
        end
        return normpath(joinpath(folderpath, first(candidates)))
    end
    @assert format in (:jdf, :arrow) "format=$(format) must be :auto, :jdf or :arrow"
    return normpath(joinpath(folderpath, _table_filename(filename, format)))
end

function _table_candidates(filename::AbstractString; preferred::Symbol=dfformat())
    normalized = replace(normpath(String(filename)), '\\' => '/')
    _, ext = splitext(normalized)
    lowered = lowercase(ext)
    @assert preferred in (:jdf, :arrow) "preferred=$(preferred) must be :jdf or :arrow"

    candidates = String[]
    for stem in _table_stems(normalized)
        if lowered == ".arrow"
            append!(candidates, preferred == :jdf ? [stem * ".jdf", stem * ".arrow"] : [stem * ".arrow", stem * ".jdf"])
        elseif lowered == ".jdf"
            append!(candidates, preferred == :arrow ? [stem * ".arrow", stem * ".jdf"] : [stem * ".jdf", stem * ".arrow"])
        else
            append!(candidates, preferred == :arrow ? [stem * ".arrow", stem * ".jdf"] : [stem * ".jdf", stem * ".arrow"])
        end
    end
    return unique(candidates)
end

_table_storage_exists(filepath::AbstractString, format::Symbol)::Bool = format == :jdf ? isdir(filepath) : isfile(filepath)

_arrow_stringify(value) = ismissing(value) ? missing : string(value)

"Return `true` if a column element type can be stored in Arrow without coercion."
function _arrow_native_type(T::Type)::Bool
    return T <: Union{Missing, Bool, Integer, AbstractFloat, AbstractString, Dates.TimeType, AbstractChar}
end

"Return the smallest signed integer type that can represent the observed enum codes."
function _smallest_signed_type(lo::Int, hi::Int)::DataType
    if (typemin(Int8) <= lo) && (hi <= typemax(Int8))
        return Int8
    elseif (typemin(Int16) <= lo) && (hi <= typemax(Int16))
        return Int16
    elseif (typemin(Int32) <= lo) && (hi <= typemax(Int32))
        return Int32
    end
    return Int64
end

"Return the smallest unsigned integer type that can represent the observed values."
function _smallest_unsigned_type(hi::Int)::DataType
    if hi <= typemax(UInt8)
        return UInt8
    elseif hi <= typemax(UInt16)
        return UInt16
    elseif hi <= typemax(UInt32)
        return UInt32
    end
    return UInt64
end

"Determine a compact storage type for an enum-backed column."
function _enum_storage_type(values)::DataType
    seen = false
    lo = typemax(Int)
    hi = typemin(Int)
    for value in values
        ismissing(value) && continue
        seen = true
        code = Int(value)
        lo = min(lo, code)
        hi = max(hi, code)
    end
    return seen ? _smallest_signed_type(lo, hi) : Int8
end

"Determine a compact integer storage type for a numeric column based on its observed range."
function _integer_storage_type(values, T::Type)::DataType
    seen = false
    lo = typemax(Int)
    hi = typemin(Int)
    for value in values
        ismissing(value) && continue
        seen = true
        intval = Int(value)
        lo = min(lo, intval)
        hi = max(hi, intval)
    end
    if !seen
        return T <: Unsigned ? UInt8 : Int8
    elseif lo >= 0
        return _smallest_unsigned_type(hi)
    end
    return _smallest_signed_type(lo, hi)
end

"Convert enum-backed values to compact signed integer codes while preserving missings."
function _enum_codes(values)
    storagetype = _enum_storage_type(values)
    return [ismissing(value) ? missing : storagetype(Int(value)) for value in values]
end

"Convert integer columns to the smallest compatible signed or unsigned type while preserving missings."
function _compact_integer_values(values)
    storagetype = _integer_storage_type(values, Base.nonmissingtype(eltype(values)))
    return [ismissing(value) ? missing : storagetype(value) for value in values]
end

"Convert values to a categorical representation that Arrow stores as dictionary-encoded while preserving missings."
function _arrow_dictencoded_categorical(values)
    normalized = _arrow_stringify.(values)
    return CategoricalArrays.CategoricalArray(normalized)
end

"Prepare Arrow columns without copying unchanged native vectors or modifying the input table."
function _arrow_safe_table(table)
    df = DataFrames.DataFrame(table; copycols=false)
    for name in DataFrames.names(df)
        column = df[!, name]
        colsym = Symbol(name)
        T = Base.nonmissingtype(eltype(column))
        if T <: Enum
            df[!, name] = _arrow_dictencoded_categorical(column)
        elseif column isa Arrow.Primitive && T <: Dates.TimeType
            # Materialize timestamps to retain canonical Julia/Arrow extension metadata.
            df[!, name] = copy(column)
        elseif column isa Arrow.DictEncoded && T <: CategoricalArrays.CategoricalValue
            # Arrow needs the categorical extension's array, not its encoded wrapper.
            df[!, name] = copy(column)
        elseif (column isa CategoricalArrays.CategoricalArray) || (T <: CategoricalArrays.CategoricalValue)
            df[!, name] = column
        elseif (colsym == :coin) && (T <: AbstractString)
            df[!, name] = _arrow_dictencoded_categorical(column)
        elseif (T <: Integer) && !(T <: Bool)
            df[!, name] = _compact_integer_values(column)
        elseif !_arrow_native_type(T)
            df[!, name] = _arrow_dictencoded_categorical(column)
        end
    end
    return df
end

"Return whether a stored table exists in the requested or auto-detected format."
function tableexists(filename::AbstractString; folderpath=logfolder(), format::Symbol=:auto)::Bool
    if format == :auto
        for candidate in _table_candidates(filename; preferred=dfformat())
            candidate_format = endswith(lowercase(candidate), ".arrow") ? :arrow : :jdf
            if _table_storage_exists(normpath(joinpath(folderpath, candidate)), candidate_format)
                return true
            end
        end
        return false
    end
    @assert format in (:jdf, :arrow) "format=$(format) must be :auto, :jdf or :arrow"
    return _table_storage_exists(tablepath(filename; folderpath=folderpath, format=format), format)
end

"""
Write a table in JDF or Arrow format and return the resulting path. Arrow files are written in stream format so they can be appended later.
`metadata` key/value pairs are stored as Arrow schema metadata (Arrow only, not with `append`) and can be read with `tablemetadata`.
Set `preserveschema=true` for native Arrow tables whose batches must retain identical column
types and string values: do not compact integers or independently dictionary-encode coins.
"""
function writetable(table, filename::AbstractString; folderpath=logfolder(), format::Symbol=:jdf, append::Bool=false, metadata::Union{Nothing, AbstractDict{String, String}}=nothing, preserveschema::Bool=false)
    @assert format in (:jdf, :arrow) "format=$(format) must be :jdf or :arrow"
    @assert !(append && (format != :arrow)) "append=true is only supported for format=:arrow"
    @assert isnothing(metadata) || ((format == :arrow) && !append) "metadata requires format=:arrow without append; got format=$(format) append=$(append)"
    @assert !preserveschema || format == :arrow "preserveschema requires format=:arrow, got format=$format"
    filepath = tablepath(filename; folderpath=folderpath, format=format)
    mkpath(dirname(filepath))
    if format == :jdf
        (verbosity >= 3) && println("$(EnvConfig.now()) writing JDF dataframe to $filepath")
        JDF.savejdf(filepath, DataFrames.DataFrame(table))
    else
        safetable = preserveschema ? table : _arrow_safe_table(table)
        if append && isfile(filepath)
            (verbosity >= 3) && println("$(EnvConfig.now()) appending Arrow dataframe to $filepath")
            Arrow.append(filepath, safetable)
        else
            (verbosity >= 3) && println("$(EnvConfig.now()) writing Arrow dataframe to $filepath")
            # write a new file and rename it, because truncating a file in place breaks still memory mapped readers of it
            tmppath = filepath * ".tmp"
            if isnothing(metadata)
                Arrow.write(tmppath, safetable; file=false)
            else
                Arrow.write(tmppath, safetable; file=false, metadata=Dict{String, String}(metadata))
            end
            mv(tmppath, filepath; force=true)
        end
    end
    return filepath
end

"Return the Arrow schema metadata written via `writetable(...; metadata)` or `nothing` if the table does not exist."
function tablemetadata(filename::AbstractString; folderpath=logfolder())::Union{Nothing, Dict{String, String}}
    filepath = tablepath(filename; folderpath=folderpath, format=:arrow)
    _table_storage_exists(filepath, :arrow) || return nothing
    meta = Arrow.getmetadata(Arrow.Table(filepath))
    return isnothing(meta) ? Dict{String, String}() : Dict{String, String}(String(k) => String(v) for (k, v) in meta)
end

"Read a stored table in JDF or Arrow format. With `format=:auto`, the preferred default format is tried first and the other format is used as fallback. Set `materialize=false` to keep Arrow tables in their lazy form, and `copycols=true` only when the caller needs to mutate the loaded dataframe."
function readtable(filename::AbstractString; folderpath=logfolder(), format::Symbol=:auto, preferred::Symbol=dfformat(), materialize::Bool=true, copycols::Bool=false)
    if format == :auto
        for candidate in _table_candidates(filename; preferred=preferred)
            candidate_format = endswith(lowercase(candidate), ".arrow") ? :arrow : :jdf
            filepath = normpath(joinpath(folderpath, candidate))
            if _table_storage_exists(filepath, candidate_format)
                (verbosity >= 3) && println("$(EnvConfig.now()) reading dataframe from $filepath")
                return readtable(candidate; folderpath=folderpath, format=candidate_format, preferred=preferred, materialize=materialize, copycols=copycols)
            end
        end
        (verbosity >= 2) && println("$(EnvConfig.now()) no data found for $(normpath(joinpath(folderpath, filename)))")
        return nothing
    end

    @assert format in (:jdf, :arrow) "format=$(format) must be :auto, :jdf or :arrow"
    filepath = tablepath(filename; folderpath=folderpath, format=format)
    if !_table_storage_exists(filepath, format)
        (verbosity >= 2) && println("$(EnvConfig.now()) no data found for $(filepath)")
        return nothing
    end

    if format == :jdf
        (verbosity >= 4) && print("$(EnvConfig.now()) loading JDF dataframe from $(filepath) ... ")
        df = DataFrames.DataFrame(JDF.loadjdf(filepath))
        (verbosity >= 4) && println("$(EnvConfig.now()) loaded $(size(df, 1)) rows successfully")
        return df
    end

    (verbosity >= 4) && print("$(EnvConfig.now()) loading Arrow table from $(filepath) ... ")
    table = Arrow.Table(filepath)
    if materialize
        df = DataFrames.DataFrame(table; copycols=copycols)
        (verbosity >= 4) && println("$(EnvConfig.now()) loaded $(size(df, 1)) rows successfully")
        return df
    end
    return table
end

"Save a dataframe using the preferred or explicitly supplied storage format."
savedf(df, filename; folderpath=logfolder(), format::Symbol=dfformat(), metadata::Union{Nothing, AbstractDict{String, String}}=nothing) = writetable(df, filename; folderpath=folderpath, format=format, metadata=metadata)

"Append a dataframe to an existing Arrow table, or create it if it does not exist yet."
appenddf(df, filename; folderpath=logfolder()) = writetable(df, filename; folderpath=folderpath, format=:arrow, append=true)

"Read a dataframe using the preferred or explicitly supplied storage format, with fallback to the alternate format when available. Use `copycols=true` only when the caller intends to mutate the returned dataframe."
readdf(filename; folderpath=logfolder(), format::Symbol=dfformat(), copycols::Bool=false) = readtable(filename; folderpath=folderpath, format=:auto, preferred=format, copycols=copycols)

"Backward-compatible cache existence check that works for both JDF directories and Arrow files."
isfolder(filename; folderpath=logfolder()) = tableexists(filename; folderpath=folderpath, format=:auto)

function deletefolder(filename; folderpath=logfolder())
    deleted = false
    candidates = unique(vcat([filename], _table_candidates(filename; preferred=dfformat())))
    for candidate in candidates
        filepath = normpath(joinpath(folderpath, candidate))
        if isdir(filepath) || isfile(filepath)
            (verbosity >= 3) && println("$(EnvConfig.now()) deleting $(filepath)")
            rm(filepath; force=true, recursive=true)
            deleted = true
        end
    end
    if !deleted
        (verbosity >= 3) && println("$(EnvConfig.now()) no deletion due to missing $(normpath(joinpath(folderpath, filename)))")
    end
end

" set project dir as working dir "
function setprojectdir()
    cd("$(@__DIR__)/../..")  #! assumes a fixed folder structure with EnvConfig as a package within the project folder
    Pkg.activate(pwd())
    # println("activated $(pwd())")
    return pwd()
end

datafolderpath(subfolder=nothing) = isnothing(subfolder) ? normpath(joinpath(tradingfolder, datafolder)) : normpath(joinpath(tradingfolder, datafolder, subfolder))

function datafile(mnemonic::String, subfolder=nothing, extension=".jdf")
    p = datafolderpath(subfolder)
    if !isdir(p)
        println("EnvConfig $(now()): creating folder $p")
        mkpath(p)
    end
    # no file existence checks here because it may be new file
    return isnothing(subfolder) ? normpath(joinpath(tradingfolder, datafolder, mnemonic * extension)) : normpath(joinpath(tradingfolder, datafolder, subfolder, mnemonic * extension))
end

"""Return the active exchange root for per-coin Arrow artifacts, defaulting to `~/crypto/Bybit`, and create it if missing."""
function coinspath()
    isdir(activecoinspath) || mkpath(activecoinspath)
    return activecoinspath
end

"""
    coinfolderpath(basecoin::AbstractString, quotecoin::AbstractString=pairquote, subfolder=nothing)

Return the folder for a coin-pair artifact under the active exchange root, creating
it on first use. Examples include `Bybit/BTC-USDT/ohlcv.arrow` and
`Bybit/BTC-USDT/features/F09.arrow`.
"""
function coinfolderpath(basecoin::AbstractString, quotecoin::AbstractString=pairquote, subfolder=nothing)
    pairfolder = uppercase(basecoin) * "-" * uppercase(quotecoin)
    folderpath = isnothing(subfolder) ? normpath(joinpath(coinspath(), pairfolder)) : normpath(joinpath(coinspath(), pairfolder, subfolder))
    if !isdir(folderpath)
        println("EnvConfig $(now()): creating folder $folderpath")
        mkpath(folderpath)
    end
    return folderpath
end

"""
    coinfile(basecoin::AbstractString, quotecoin::AbstractString, artifact::AbstractString;
             subfolder=nothing, extension=".arrow")

Return the full path of a shared per-coin artifact file under `coins/`.
Legacy JDF lookup/backfill is handled separately by the read helpers.
"""
function coinfile(basecoin::AbstractString, quotecoin::AbstractString, artifact::AbstractString; subfolder=nothing, extension=".arrow")
    ext = startswith(extension, ".") ? extension : "." * extension
    return normpath(joinpath(coinfolderpath(basecoin, quotecoin, subfolder), artifact * ext))
end

function getdatafolder(folder, newfolder=false)
    folder = newfolder ? folder * runid() : folder
    p = normpath(joinpath(tradingfolder, folder))
    if !isdir(p)
        println("EnvConfig $(now()): creating folder $p")
        mkpath(p)
    end
    return folder
end

function init(mode::Mode; newdatafolder=false)
    global configmode = mode
    global bases, trainingbases, datafolder
    global authorization

    authorization = Authentication()
    if configmode == production
        bases = [
            "btc"]
        trainingbases = [
            "btc"]
        datafolder = getdatafolder("Features", newdatafolder)
    elseif  configmode == training
        # trainingbases = bases = ["btc"]
        # trainingbases = bases = ["btc", "xrp", "eos"]
        datafolder = getdatafolder("Features", newdatafolder)
        trainingbases = [
            "btc"]
        bases = [
            "btc"]
        # trainingbases = [
        #     "btc", "xrp", "eos", "bnb", "eth", "ltc", "trx", "matic", "link", "theta"]
        # datafolder = "TrainingOHLCV"
    elseif configmode == test
        trainingbases = bases = ["SINEUSDT", "DOUBLESINEUSDT"]
        # trainingbases = ["SINEUSDT", "DOUBLESINEUSDT"]
        # bases = ["SINEUSDT", "DOUBLESINEUSDT"]
        datafolder = getdatafolder("TestFeatures", newdatafolder)
        # datafolder = "Features"
    else
        Logging.@error("invalid Config mode $configmode")
    end
    bases = uppercase.(bases)
    trainingbases = uppercase.(trainingbases)
end

function backupfilename(filenameprefix, backupnbr, filenameextension)
    bfn = join([filenameprefix, string(backupnbr)], "_")
    if !isnothing(filenameextension)
        bfn = join([bfn, filenameextension], ".")
    end
    return bfn
end

function savebackup(filename; maxbackups=100)
    ret = []
    if isdir(filename) || isfile(filename)
        backupnbr = 1
        sfn1 = rsplit(filename, "."; limit=2)
        if length(sfn1) > 1
            filenameprefix = sfn1[1]
            filenameextension = sfn1[2]
        else # no filenameextension
            filenameprefix = filename
            filenameextension = nothing
        end
        bfn = backupfilename(filenameprefix, backupnbr, filenameextension)
        ret = push!(ret, bfn)
        while isdir(bfn) || isfile(bfn)
            if backupnbr == maxbackups
                rm(backupfilename(filenameprefix, 1, filenameextension), force=true, recursive=true) # remove oldest backup
                (verbosity >= 3) && println("rm($(backupfilename(filenameprefix, 1, filenameextension)))")
                for bnr in 2:backupnbr
                    (verbosity >= 3) && println("mv($(backupfilename(filenameprefix, bnr, filenameextension)), $(backupfilename(filenameprefix, bnr-1, filenameextension)))")
                    mv(backupfilename(filenameprefix, bnr, filenameextension), backupfilename(filenameprefix, bnr-1, filenameextension))
                end
            else
                backupnbr += 1
                bfn = backupfilename(filenameprefix, backupnbr, filenameextension)
                ret = push!(ret, bfn)
            end
        end
        (verbosity >= 3) && println("folder=$(pwd()) filename=$filename, backupfilename=$bfn, sfn1=$sfn1, filenameprefix=$filenameprefix, backupnbr=$backupnbr, filenameextension=$filenameextension")
        mv(filename, bfn)
    end
    (verbosity >= 3) && println("maxbackups=$maxbackups, backupnbr=$backupnbr, ret=$ret")
    return ret
end

#region abstract-configuration

"""
Provides a facility to write a configuration into 1 row of a DataFrame and retrieve it for configuring types, e.g. Features, Targets, Classiifers.
The subtype shall implement a property `cfg` to maintain the DataFrame of all configurations of that subtype.
`cfgid` is an Integer identifier of a configuration but also used as direct access row index within the `cfg` DataFrame.
"""
abstract type AbstractConfiguration end

"Returns the configuration id in case the configuration is already registered or registers configuration persistently and returns cfgset configuration identifier"
function configurationid(cfgset::AbstractConfiguration, config::NamedTuple)::Integer
    return _configurationid(cfgset, config)
end

function configurationid(cfgset::AbstractConfiguration, config::DataFrames.DataFrameRow)::Integer
    return _configurationid(cfgset, config)
end

function _configurationid(cfgset::AbstractConfiguration, config)::Integer
    if !hasproperty(cfgset, :cfg)
        return 0
    end
    if size(cfgset.cfg, 1) > 0
        match = nothing
        for k in keys(config)
            if k != :cfgid
                match2 = isa(config[k], AbstractFloat) ? isapprox.(cfgset.cfg[!, k], config[k]) : cfgset.cfg[!, k] .== config[k]
                # (verbosity >=3) && println("$k = $match2")
                match = isnothing(match) ? match2 : match .& match2
            else
                # (verbosity >=3) && println("cfgid = $k")
            end
        end
        indices = findall(match)
    else
        indices = []
    end
    cfgid = 0
    if length(indices) == 0
        cfgid = length(cfgset.cfg[!, :cfgid]) > 0 ? maximum(cfgset.cfg[!, :cfgid]) + 1 : 1
        push!(cfgset.cfg, (;config..., cfgid))
        (verbosity >= 3) && println("raw config = $config config=$((;config..., cfgid))  cfg=$(cfgset.cfg)")
        writeconfigurations(cfgset)
    else
        @assert length(indices) == 1 "unexpected multiple entries $(indices) for the same configuration $(cfgset.cfg)"
        cfgid = cfgset.cfg[indices[1], :cfgid]
        @assert cfgid == indices[1] "config id ($cfgid) != index ($(indices[1]))"
    end
    @assert !isnothing(cfgid)
    return cfgid
end

"Returns the DataFrameRow that matches "
function configuration(cfgset::AbstractConfiguration, cfgid::Integer)
    if !hasproperty(cfgset, :cfg)
        return (cfgid=cfgid)
    end
    @assert cfgid <= size(cfgset.cfg, 1) "config id ($cfgid) > size(cfgset.cfg)=$(size(cfgset.cfg, 1)), config=$(cfgset.cfg)"
    @assert cfgset.cfg[cfgid, :cfgid] == cfgid "config id ($cfgid) != index ($(cfgset.cfg[cfgid, :cfgid]))"
    return cfgset.cfg[cfgid, :]
end


filename(cfgset::AbstractConfiguration; format::Symbol=:arrow) = EnvConfig.tablepath(string(typeof(cfgset)) * "Config"; folderpath=EnvConfig.datafolderpath("Config"), format=format)

"Writes the cfgset DataFrame config file into field cfg"
function writeconfigurations(cfgset::AbstractConfiguration)
    if !hasproperty(cfgset, :cfg)
        return
    end
    stem = string(typeof(cfgset)) * "Config"
    folderpath = EnvConfig.datafolderpath("Config")
    fn = EnvConfig.savedf(cfgset.cfg, stem; folderpath=folderpath, format=:arrow)
    (verbosity >=3) && println("saved config in cfgfilename=$fn")
    legacyfile = filename(cfgset; format=:jdf)
    if isdir(legacyfile) || isfile(legacyfile)
        rm(legacyfile; force=true, recursive=true)
    end
end

"""
Reads the cfgset DataFrame config file from field cfg. If no config file then an empty DataFrame is created according to optparams.
`optparams` denotes for each dict pair a column as key and a vector of config parameters. The eltype of that vector is used as column type.
"""
function readconfigurations!(cfgset::AbstractConfiguration, optparams::Dict=Dict())
    if !hasproperty(cfgset, :cfg)
        return cfgset
    end
    stem = string(typeof(cfgset)) * "Config"
    folderpath = EnvConfig.datafolderpath("Config")
    fn = filename(cfgset; format=:arrow)
    loaded = EnvConfig.readdf(stem; folderpath=folderpath, format=:arrow, copycols=true)
    if !isnothing(loaded)
        cfgset.cfg = DataFrames.DataFrame(loaded; copycols=true)
        if isnothing(cfgset.cfg)
            @error "Loading $fn failed"
            cfgset.cfg = emptyconfigdf(cfgset, optparams)
        else
            (verbosity >= 2) && println("\r$(EnvConfig.now()) Loaded cfgset config from $fn")
            legacyfile = filename(cfgset; format=:jdf)
            if isdir(legacyfile) || isfile(legacyfile)
                rm(legacyfile; force=true, recursive=true)
            end
        end
    else
        (verbosity >= 2) && println("\r$(EnvConfig.now()) No configuration file $fn found")
        cfgset.cfg = emptyconfigdf(cfgset, optparams)
        (verbosity >= 3) && println("\r$(EnvConfig.now()) empty cfgset config $(cfgset.cfg)")
    end
    return cfgset
end

function emptyconfigdf(cfgset::AbstractConfiguration, optparams::Dict=Dict())
    (verbosity >= 3) && println("AbstractConfiguration emptyconfigdf of $(typeof(cfgset))")
    df = DataFrames.DataFrame(
        cfgid=Int16[]  # config identificator
    )
    for (col, vec) in optparams
        coltype = eltype(vec)
        df[!, col] = Vector{coltype}()
    end
    return df
end

#endregion abstract-configuration

end # module
