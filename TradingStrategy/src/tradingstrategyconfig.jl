artificialpatterns = ["SINE", "DOUBLESINE"]
stablecoins = stablecoins = [
    "USDT",
    "USDC",
    "DAI",
    "FDUSD",
    "PYUSD",
    "TUSD",
    "EURS",
    "EUROC",
    "PAXG",
    "XAUT"
]
testcoins() = artificialpatterns
traincoins() = ["1INCH", "AAVE", "ACH", "ADA", "AI16Z", "ALGO", "ANKR", "APEX", "APE", "APT", "ARB", "AR", "ATOM", "AVAX", "AXS", "BCH", "BNB", "BONK", "BRETT", "BTC", "C98", "CAKE", "CARV", "CELO", "CHILLGUY", "CHZ", "COMP", "CRV", "CTC", "DEEP", "DEGEN", "DGB", "DOGE", "DOGS", "DOT", "DRIFT", "DYDX", "EGLD", "ELX", "ENA", "ENJ", "ENS", "EOS", "ETC", "ETH", "FET", "FIL", "FIRE", "FLOCK", "FLOKI", "FLOW", "FTM", "FTT", "FXS", "GALA", "GAL", "GLMR", "GMT", "GOAT", "GPS", "GRASS", "GRT", "HBAR", "HFT", "HNT", "HOOK", "HOT", "H", "ICP", "ID", "IMX", "INIT", "INJ", "IP", "JASMY", "JUP", "KAS", "KAVA", "KLAY", "KSM", "LDO", "LINK", "LRC", "LTC", "LUNA", "LUNC", "MAGIC", "MANA", "MASK", "MATIC", "MAVIA", "MBOX", "MERL", "MINA", "MKR", "MNT", "MOVE", "MYRO", "NAKA", "NEAR", "NOT", "NXPC", "OMG", "ONDO", "ONE", "OP", "PENGU", "PEOPLE", "PEPE", "PLANET", "PLUME", "POL", "POPCAT", "PUFFER", "PUMP", "PYTH", "QNT", "QTUM", "RDNT", "RENDER", "RNDR", "ROSE", "RUNE", "RVN", "SAND", "SC", "SEI", "SERAPH", "SHIB", "SNX", "SOL", "SPX", "STETH", "STG", "STRK", "STX", "SUI", "SUNDOG", "SUSHI", "TAI", "THETA", "TIA", "TON", "TRUMP", "TRX", "TWT", "UNI", "UXLINK", "VIRTUAL", "WAVES", "WAXP", "WIF", "WLD", "XLM", "XRP", "XTER", "XTZ", "XWG", "X", "YFI", "ZEN", "ZIL", "ZRX"]
traincoins_v2_vec = ["0G", "1INCH", "2Z", "AAVE", "ACH", "ADA", "AERO", "AEVO", "AGI", "AGLA", "AI16Z", "AIOZ", "AIXBT", "AKI", "ALCH", "ALGO", "ALT", "ANIME", "ANKR", "APE", "APEX", "APRS", "APT", "AR", "ARB", "ARKM", "ASTER", "ATH", "ATOM", "AVA", "AVAX", "AVL", "AVNT", "AXL", "AXS", "AZTEC", "B3", "BABYDOGE", "BAN", "BARD", "BASED", "BB", "BBQ", "BCH", "BEAM", "BERA", "BICO", "BLAST", "BLUR", "BMT", "BNB", "BOBA", "BOME", "BONK", "BR", "BRETT", "BSB", "BTC", "C98", "CAKE", "CAMP", "CARV", "CATI", "CC", "CELO", "CFG", "CGPT", "CHILLGUY", "CHZ", "COMP", "COOK", "COOKIE", "COQ", "CORE", "CPOOL", "CRV", "CTC", "CYBER", "DATA", "DEEP", "DEGEN", "DGB", "DIAM", "DOGE", "DOGS", "DOLO", "DOP1", "DOT", "DRIFT", "DYDX", "DYM", "EDGE", "EGLD", "EIGEN", "ELX", "ENA", "ENJ", "ENS", "ENSO", "EOS", "EPT", "ERA", "ETC", "ETH", "ETHFI", "ETHW", "F", "FAR", "FB", "FET", "FHE", "FIDA", "FIL", "FIRE", "FITFI", "FLOCK", "FLOKI", "FLOW", "FLR", "FLT", "FON", "FOXY", "FTM", "FTT", "FUEL", "FXS", "G7", "GAL", "GALA", "GALAXIS", "GLMR", "GMT", "GMX", "GOAT", "GPS", "GPT", "GRAM", "GRASS", "GRT", "H", "HAEDAL", "HBAR", "HFT", "HLG", "HMSTR", "HNT", "HOLO", "HOME", "HOOK", "HOT", "HUMA", "HYPE", "HYPER", "ICNT", "ICP", "ID", "IMX", "INIT", "INJ", "IO", "IP", "JASMY", "JTO", "JUP", "KAIA", "KAS", "KAVA", "KDA", "KLAY", "KMNO", "KSM", "LA", "LADYS", "LAYER", "LDO", "LEVER", "LFT", "LGX", "LINEA", "LINK", "LIT", "LMWR", "LRC", "LTC", "LUNA", "LUNC", "MAGIC", "MAJOR", "MANA", "MANTA", "MASA", "MASK", "MATIC", "MAVIA", "MBOX", "ME", "MEME", "MEMEFI", "MERL", "MET", "METH", "MEW", "MILK", "MINA", "MKR", "MLK", "MNT", "MOCA", "MOG", "MON", "MORPHO", "MOVE", "MOVR", "MYRO", "NAKA", "NEAR", "NEIRO", "NEON", "NGL", "NIBI", "NLK", "NOT", "NS", "NXPC", "OL", "OM", "OMG", "OMNI", "ONDO", "ONE", "OP", "ORDER", "ORDI", "PAAL", "PARTI", "PENDLE", "PENGU", "PEOPLE", "PEPE", "PERP", "PLANET", "PLUME", "PNUT", "POL", "PONKE", "POPCAT", "PORT3", "PORTAL", "PPT", "PRCL", "PRIME", "PROVE", "PUFFER", "PUMP", "PURSE", "PYTH", "QNT", "QTUM", "RATS", "RDNT", "RECALL", "RENDER", "RESOLV", "RNDR", "ROAM", "ROOT", "ROSE", "RSS3", "RUNE", "RVN", "S", "SAFE", "SAND", "SATS", "SC", "SCR", "SCRT", "SEI", "SEOR", "SERAPH", "SFUND", "SHIB", "SHRAP", "SIGN", "SIS", "SNX", "SOL", "SOLV", "SOMI", "SONIC", "SOSO", "SPEC", "SPELL", "SPK", "SPX", "SQR", "SSV", "STETH", "STG", "STOP", "STRK", "STX", "SUI", "SUN", "SUNDOG", "SUPRA", "SUSHI", "SWELL", "SXT", "TA", "TAC", "TAI", "TAIKO", "THETA", "TIA", "TNSR", "TOKEN", "TOMI", "TON", "TOSHI", "TOWNS", "TRUMP", "TRX", "TWT", "UMA", "UNI", "USDC", "USDE", "USTC", "UXLINK", "VELO", "VENOM", "VET", "VIRTUAL", "VRA", "W", "WAL", "WAVES", "WAXP", "WCT", "WEN", "WIF", "WLD", "WLFI", "WOO", "X", "XAI", "XAN", "XAUT", "XCAD", "XDC", "XEC", "XION", "XLM", "XPL", "XRP", "XTER", "XTZ", "XWG", "YB", "YFI", "ZAMA", "ZBT", "ZEN", "ZETA", "ZIG", "ZIL", "ZK", "ZKC", "ZKJ", "ZKL", "ZORA", "ZRC", "ZRO", "ZRX"]
traincoins_v2() = setdiff(traincoins_v2_vec, artificialpatterns, stablecoins)
settypes() = ["train", "test", "eval"]

partitionconfig02() = (samplesets = ["train", "test", "train", "train", "eval", "train"], partitionsize=24*60, gapsize=8*60, minpartitionsize=12*60, maxpartitionsize=2*24*60)

#region TradingStrategies
"""Interface for named trading-strategy configuration presets."""
abstract type AbstractStrategyConfig end

"""A named strategy preset whose symbol parameter is its stable mnemonic."""
struct StrategyPreset{Id} <: AbstractStrategyConfig end

const STRATEGY_CONFIGS = Dict{String, Function}()
const FEATURE_CONFIGS = Dict{String, Function}()
const TARGET_CONFIGS = Dict{String, Function}()

"""Register a uniquely named factory, rejecting duplicate IDs and factories."""
function _registerfactory!(configs::Dict{String, Function}, id::String, factory::Function; label::String)
    matchingids = [key for key in keys(configs) if lowercase(key) == lowercase(id)]
    @assert isempty(matchingids) "$(label) id=$(id) is already registered as $(matchingids)"
    matchingfactories = [key for (key, registered) in configs if registered === factory]
    @assert isempty(matchingfactories) "$(label) factory=$(factory) is already registered as $(matchingfactories)"
    configs[id] = factory
    return nothing
end

"""Return the unique registered ID of `factory`, failing if it is missing or ambiguous."""
function _registeredfactoryid(configs::AbstractDict{String, Function}, factory::Function; label::String)::String
    matches = [id for (id, registered) in configs if registered === factory]
    @assert length(matches) == 1 "$(label) factory=$(factory) has registered ids=$(matches); expected exactly one"
    return only(matches)
end

"""Register a feature factory under its artifact ID."""
registerfeature!(id::String, factory::Function) = _registerfactory!(FEATURE_CONFIGS, id, factory; label="features")

"""Register a target factory under its artifact ID."""
registertarget!(id::String, factory::Function) = _registerfactory!(TARGET_CONFIGS, id, factory; label="targets")

"Return the mnemonic embedded in a strategy preset type."
function strategyid(::StrategyPreset{Id})::String where {Id}
    return string(Id)
end

"Register a strategy factory under its preset mnemonic, rejecting duplicate definitions."
function registerstrategy!(factory::Function, preset::StrategyPreset)
    id = strategyid(preset)
    _registerfactory!(STRATEGY_CONFIGS, id, factory; label="strategy")
    return nothing
end

"""Return the mnemonic registered for a strategy factory."""
strategyid(factory::Function)::String = _registeredfactoryid(STRATEGY_CONFIGS, factory; label="strategy")

"Return the StrategyConfig template registered for `preset`."
strategytemplate(preset::StrategyPreset)::StrategyConfig = strategytemplate(strategyid(preset))

"""S01: gain-limit reversal with a four-hour window, 0.6 threshold, 5% stop loss, and 500 quote budget."""
function strategy_S01()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.6, makerfee=0.0025, stoploss=0.05f0),
        maxbudgetquote=500f0,
        makerfee=0.0025)
end
registerstrategy!(strategy_S01, StrategyPreset{:S01}())
"""S02: gain-limit reversal with a four-hour window and 0.6 opening threshold."""
function strategy_S02()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.6, makerfee=0.0025),
        makerfee=0.0025)
end
registerstrategy!(strategy_S02, StrategyPreset{:S02}())
# original: tradingstrategy03() = TradingStrategy.StrategyConfig(algorithm=TradingStrategy.gain_limit_reversal!, algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.6), makerfee=0.0015)
"""S03: gain-limit reversal with a 0.3 threshold, 0.1% gain increment, and 5% stop loss."""
function strategy_S03()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.3, makerfee=0.0025, incrementgain=0.001f0, stoploss=0.05f0),
        makerfee=0.0025,
        takerfee=0.004,
        enforcemakerlimits=true)
end
registerstrategy!(strategy_S03, StrategyPreset{:S03}())
"""S04: gain-limit reversal with a 0.4 threshold and zero buy gain."""
function strategy_S04()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.4, buygain=0f0, makerfee=0.0025),
        makerfee=0.0025)
end
registerstrategy!(strategy_S04, StrategyPreset{:S04}())
"""S05: gain-limit reversal with a 0.6 threshold and 0.2% minimum price delta."""
function strategy_S05()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.6, minpricedelta=0.002f0, makerfee=0.0025),
        makerfee=0.0025)
end
registerstrategy!(strategy_S05, StrategyPreset{:S05}())
"""S06: gain-limit reversal with a 0.6 threshold and 0.2% minimum price delta."""
function strategy_S06()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.6, minpricedelta=0.002f0, makerfee=0.0025),
        makerfee=0.0025)
end
registerstrategy!(strategy_S06, StrategyPreset{:S06}())
"""S07: gain-limit reversal with a 0.4 threshold, zero gain increment, and 5% stop loss."""
function strategy_S07()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal!,
        algorithmconfig=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.4, makerfee=0.0025, incrementgain=0f0, stoploss=0.05f0),
        makerfee=0.0025,
        takerfee=0.004,
        enforcemakerlimits=true)
end
registerstrategy!(strategy_S07, StrategyPreset{:S07}())
"""S08: below-regression gain-limit reversal with a 0.5% trigger distance and disabled regression windows."""
function strategy_S08()
    TradingStrategy.StrategyConfig(
        algorithm=TradingStrategy.gain_limit_reversal_below_regression!,
        algorithmconfig=TradingStrategy.GainLimitReversalBelowRegressionConfig(
            gainlimit=TradingStrategy.GainLimitReversalConfig(maxwindow=4*60, openthreshold=0.4, buygain=0.001f0, incrementgain=0f0, makerfee=0.0025),
            triggerdist=0.005f0,
            triggerregrwindow=0, # zero disables the trigger regression window, previously 12*60
            trendregrwindow=0, # zero disables the trend regression window, previously 24*60
            trendgainthreshold=0.01f0 / 4f0),
        makerfee=0.0025,
        takerfee=0.004,
        enforcemakerlimits=true)
end
registerstrategy!(strategy_S08, StrategyPreset{:S08}())
"Return a below-regression strategy configuration using the supplied gain and window settings."
gainlimitreversal_belowregression_config(;buygain, sellgain, triggerdist, incrementgain, commonwindow)::StrategyConfig = TradingStrategy.StrategyConfig(
    algorithm=TradingStrategy.gain_limit_reversal_below_regression!, 
    algorithmconfig=TradingStrategy.GainLimitReversalBelowRegressionConfig(
        gainlimit=TradingStrategy.GainLimitReversalConfig(maxwindow=commonwindow, openthreshold=0.2, buygain=buygain, sellgain=sellgain, incrementgain=incrementgain, makerfee=0.0025), 
        triggerdist=triggerdist, 
        triggerregrwindow=commonwindow, # zero disables the trigger regression window, previously 12*60, 
        trendregrwindow=commonwindow, # zero disables the trend regression window, previously 24*60, 
        trendgainthreshold=0.01f0 / 4f0), 
    makerfee=0.0025, 
    takerfee=0.004, 
    enforcemakerlimits=true)
"""S09: below-regression reversal with 0.1% buy gain, 1% sell gain, and a four-hour window."""
function strategy_S09()
    gainlimitreversal_belowregression_config(buygain=0.001f0, sellgain=0.01f0, triggerdist=0.005f0, incrementgain=0f0, commonwindow=4*60)
end
registerstrategy!(strategy_S09, StrategyPreset{:S09}())
"""S10: below-regression reversal with 0.1% buy gain, 1.5% sell gain, and a four-hour window."""
function strategy_S10()
    gainlimitreversal_belowregression_config(buygain=0.001f0, sellgain=0.015f0, triggerdist=0.01f0, incrementgain=0f0, commonwindow=4*60)
end
registerstrategy!(strategy_S10, StrategyPreset{:S10}())
"""S11: S10 parameters with a 24-hour regression and gain-limit window."""
function strategy_S11()
    gainlimitreversal_belowregression_config(buygain=0.001f0, sellgain=0.015f0, triggerdist=0.01f0, incrementgain=0f0, commonwindow=24*60)
end
registerstrategy!(strategy_S11, StrategyPreset{:S11}())
#endregion TradingStrategies

#region FeaturesConfig

" start 3* 5min with short segments and also add a 5min std element for high volatile situations then become larger "
function trendf6config01()
    featcfg = Features.Features006()
    Features.addstd!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=5, offset=5)
    Features.addgrad!(featcfg, window=5, offset=10)
    Features.addgrad!(featcfg, window=15, offset=15)
    Features.addgrad!(featcfg, window=15, offset=30)
    Features.addgrad!(featcfg, window=15, offset=45)
    Features.addgrad!(featcfg, window=60, offset=60)
    Features.addgrad!(featcfg, window=60*4, offset=120)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F01", trendf6config01)

"like trendf6config01 but without the 5min std element and only with 1* 5min regr"
function trendf6config03()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=5)
    Features.addgrad!(featcfg, window=60, offset=20)
    Features.addgrad!(featcfg, window=60*4, offset=80)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F03", trendf6config03)

"like trendf6config01 but without the 5min std and regr elements - just starting with 15min"
function trendf6config04()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=15)
    Features.addgrad!(featcfg, window=60*4, offset=75)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F04", trendf6config04)

"like trendf6config03 but the larger regr grad starting without offset"
function trendf6config05()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F05", trendf6config05)

"like trendf6config05 but with an added 12h regr grad"
function trendf6config06()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=60*12, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F06", trendf6config06)

"like trendf6config06 but with an added 3*24h regr grad"
function trendf6config07()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=60*12, offset=0)
    Features.addgrad!(featcfg, window=3*60*24, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60*5, offset=60)
    Features.addmindist!(featcfg, window=60*5, offset=60)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F07", trendf6config07)

"long trend features without offset"
function trendf6config08()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=12*60, offset=0)
    Features.addgrad!(featcfg, window=24*60, offset=0)
    Features.addgrad!(featcfg, window=3*24*60, offset=0)
    Features.addrelvol!(featcfg, short=15, long=3*24*60, offset=0)
    return featcfg
end
registerfeature!("F08", trendf6config08)

"short feature vector relying on grad without offset"
function trendf6config09()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F09", trendf6config09)

"short feature vector relying on grad without offset"
function trendf6config10()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=60*12, offset=0)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F10", trendf6config10)

"short feature vector relying on grad without offset"
function trendf6config11()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    return featcfg
end
registerfeature!("F11", trendf6config11)

"short feature vector relying on grad without offset - short regressions for SINE and DOUBLESINE only"
function trendf6config12()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=5, offset=0)
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=12*60, offset=0)
    Features.addrelvol!(featcfg, short=15, long=24*60, offset=0)
    return featcfg
end
registerfeature!("F12", trendf6config12)

"short feature vector relying on grad without offset"
function trendf6config13()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=12*60, offset=0)
    Features.addgrad!(featcfg, window=24*60, offset=0)
    Features.addgrad!(featcfg, window=3*24*60, offset=0)
    Features.addrelvol!(featcfg, short=15, long=3*24*60, offset=0)
    return featcfg
end
registerfeature!("F13", trendf6config13)

"short feature vector relying on grad without offset"
function trendf6config14()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=15, offset=0)
    Features.addgrad!(featcfg, window=60, offset=0)
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=12*60, offset=0)
    Features.addgrad!(featcfg, window=24*60, offset=0)
    Features.addrelvol!(featcfg, short=5, long=24*60, offset=0)
    return featcfg
end
registerfeature!("F14", trendf6config14)

"short feature vector relying on grad without offset"
function trendf6config15()
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=60*4, offset=0)
    Features.addgrad!(featcfg, window=12*60, offset=0)
    Features.addgrad!(featcfg, window=24*60, offset=0)
    Features.addgrad!(featcfg, window=3*24*60, offset=0)
    Features.addgrad!(featcfg, window=10*24*60, offset=0)
    Features.addrelvol!(featcfg, short=60, long=10*24*60, offset=0)
    return featcfg
end
registerfeature!("F15", trendf6config15)

"provide direction with standard deviation and their upper and lower relative bounds distance for given window"
function boundsf6config01(window)
    featcfg = Features.Features006()
    Features.addgrad!(featcfg, window=window, offset=0)
    Features.addstd!(featcfg, window=window, offset=0)
    Features.addmaxdist!(featcfg, window=window, offset=0)
    Features.addmindist!(featcfg, window=window, offset=0)
    return featcfg
end

"""F16: normalized gradients from five minutes to four hours, distances, and relative volume."""
function trendf6config16()
    featcfg = Features.Features006()
    for window in (5, 15, 60, 4*60)
        Features.addnormgrad!(featcfg, window=window)
    end
    Features.addmaxdist!(featcfg, window=60)
    Features.addmindist!(featcfg, window=60)
    Features.addrelvol!(featcfg, short=5, long=6*60)
    return featcfg
end
registerfeature!("F16", trendf6config16)

"""F17: normalized gradients from fifteen minutes to twelve hours and relative volume."""
function trendf6config17()
    featcfg = Features.Features006()
    for window in (15, 60, 4*60, 12*60)
        Features.addnormgrad!(featcfg, window=window)
    end
    Features.addrelvol!(featcfg, short=5, long=6*60)
    return featcfg
end
registerfeature!("F17", trendf6config17)

"""F18: normalized gradients from one hour to three days and relative volume."""
function trendf6config18()
    featcfg = Features.Features006()
    for window in (60, 4*60, 24*60, 3*24*60)
        Features.addnormgrad!(featcfg, window=window)
    end
    Features.addrelvol!(featcfg, short=5, long=6*60)
    return featcfg
end
registerfeature!("F18", trendf6config18)

"""Build normalized trend features for the four supplied window lengths."""
function trendf6configlst(lead, support, xsupport, trend)
    featcfg = Features.Features006()
    for window in (lead, support, xsupport, trend)
        Features.addnormgrad!(featcfg, window=window)
    end
    Features.addnormgrad!(featcfg, window=support, offset=support-1)
    Features.addregry!(featcfg, window=trend)
    Features.addrelvol!(featcfg, short=lead, long=trend)
    return featcfg
end

"""F19: normalized trend features spanning five minutes to four hours."""
trendf6config19() = trendf6configlst(5, 15, 60, 4*60)
registerfeature!("F19", trendf6config19)
"""F20: normalized trend features spanning fifteen minutes to twelve hours."""
trendf6config20() = trendf6configlst(15, 60, 4*60, 12*60)
registerfeature!("F20", trendf6config20)
"""F21: normalized trend features spanning one hour to three days."""
trendf6config21() = trendf6configlst(60, 4*60, 24*60, 3*24*60)
registerfeature!("F21", trendf6config21)

"""Extend F09 with four pivot extreme-development inputs at a 1% band and four-hour window."""
function trend6config22()
    featcfg = Features.Features006()
    Features.addnormgrad!(featcfg, window=5, offset=0)
    Features.addnormgrad!(featcfg, window=15, offset=0)
    Features.addnormgrad!(featcfg, window=60, offset=0)
    Features.addnormgrad!(featcfg, window=60*4, offset=0)
    Features.addmaxdist!(featcfg, window=60, offset=0)
    Features.addmindist!(featcfg, window=60, offset=0)
    Features.addrelvol!(featcfg, short=5, long=60*6, offset=0)
    Features.addextremes!(featcfg; bandratio=0.01, maxwindow=4*60)
    return featcfg
end
registerfeature!("F22", trend6config22)

#endregion FeaturesConfig

#region Registries

# Every reusable artifact is identified by registry ids of the components it depends on:
# - features `Fxx` -> per-coin feature store `coins/<pair>/features/Fxx.arrow`
# - targets `Txx` -> per-coin target store `coins/<pair>/targets/Txx.arrow`
# - partition `Pxx` + date range `Dxx` -> per-coin sets store `coins/<pair>/sets/Pxx_Dxx.arrow`
# - classifier `Fxx-Txx-Pxx-Mxxx-Bx[-variant]-CSxx-Dxx` -> classifier folder with NN, training index and predictions
# - trading strategy context `TS_CONFIGS` = classifier base name + strategy `Sxx`
# Content hashes of features, targets and sets configs are stored with the artifacts and asserted on load,
# i.e. a changed registry entry requires a new id.

"""T01 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T01() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T01", target_T01)

"""T02 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.05, longhold=0.03, shorthold=-0.03, shortopen=-0.05)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T02() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.05, longhold=0.03, shorthold=-0.03, shortopen=-0.05)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T02", target_T02)

"""T03 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.02, longhold=0.01, shorthold=-0.01, shortopen=-0.02)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T03() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.02, longhold=0.01, shorthold=-0.01, shortopen=-0.02)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T03", target_T03)

"""T04 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.007, longhold=0.005, shorthold=-0.005, shortopen=-0.007)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T04() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.007, longhold=0.005, shorthold=-0.005, shortopen=-0.007)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T04", target_T04)

"""T05 target preset:

    Targets.Trend04(0, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T05() = Targets.Trend04(0, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T05", target_T05)

"""T06 target preset:

    Targets.Trend04(2, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T06() = Targets.Trend04(2, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T06", target_T06)

"""T07 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.005, shorthold=-0.005, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T07() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.005, shorthold=-0.005, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T07", target_T07)

"""T08 target preset:

    Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.005, shorthold=-0.005, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T08() = Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.005, shorthold=-0.005, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T08", target_T08)

"""T09 target preset:

    Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T09() = Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T09", target_T09)

"""T10 target preset:

    Targets.Trend04(10, 1*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T10() = Targets.Trend04(10, 1*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T10", target_T10)

"""T12 target preset:

    Targets.Trend04(10, 24*60, Targets.thresholds((longopen=0.05, longhold=0.01, shorthold=-0.01, shortopen=-0.05)), holdbehaviormode=Targets.beyond_maxwindow)
"""
target_T12() = Targets.Trend04(10, 24*60, Targets.thresholds((longopen=0.05, longhold=0.01, shorthold=-0.01, shortopen=-0.05)), holdbehaviormode=Targets.beyond_maxwindow)
registertarget!("T12", target_T12)

"""T14 target preset:

    Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
"""
target_T14() = Targets.Trend04(10, 4*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
registertarget!("T14", target_T14)

"""T15 target preset:

    Targets.Trend04(10, 60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
"""
target_T15() = Targets.Trend04(10, 60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
registertarget!("T15", target_T15)

"""T16 target preset:

    Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
"""
target_T16() = Targets.Trend04(10, 2*60, Targets.thresholds((longopen=0.01, longhold=0.01, shorthold=-0.01, shortopen=-0.01)), holdbehaviormode=Targets.no_hold)
registertarget!("T16", target_T16)

"""T17 target preset:

    Targets.Trend04(60, 24*60, Targets.thresholds((longopen=0.05, longhold=0.05, shorthold=-0.05, shortopen=-0.05)), holdbehaviormode=Targets.no_hold)
"""
target_T17() = Targets.Trend04(60, 24*60, Targets.thresholds((longopen=0.05, longhold=0.05, shorthold=-0.05, shortopen=-0.05)), holdbehaviormode=Targets.no_hold)
registertarget!("T17", target_T17)

"""T18 target preset:

    Targets.TrendRegression(5, 0.01, -0.01)
"""
target_T18() = Targets.TrendRegression(5, 0.01, -0.01)
registertarget!("T18", target_T18)

"""T19 target preset:

    Targets.TrendRegression(24*60, 0.01, -0.01)
"""
target_T19() = Targets.TrendRegression(24*60, 0.01, -0.01)
registertarget!("T19", target_T19)

"""T20 target preset:

    Targets.TrendRegression(4*60, 0.005, -0.005)
"""
target_T20() = Targets.TrendRegression(4*60, 0.005, -0.005)
registertarget!("T20", target_T20)

"""T21 target preset:

    Targets.TrendRegression(3*24*60, 0.05, -0.05)
"""
target_T21() = Targets.TrendRegression(3*24*60, 0.05, -0.05)
registertarget!("T21", target_T21)

"""T22 target preset:

    Targets.TrendRegression(4*60, 0.01, -0.01)
"""
target_T22() = Targets.TrendRegression(4*60, 0.01, -0.01)
registertarget!("T22", target_T22)

"""T23 target preset:

    Targets.TrendRegression(4*60, 0.02, -0.02)
"""
target_T23() = Targets.TrendRegression(4*60, 0.02, -0.02)
registertarget!("T23", target_T23)

"""T24 target preset:

    Targets.Trend05(leadregr=5, supportregr=15, trendregr=4*60, triggerdist=0.01f0, targetgain=0.01f0, targetminutes=480)
"""
target_T24() = Targets.Trend05(leadregr=5, supportregr=15, trendregr=4*60, triggerdist=0.01f0, targetgain=0.01f0, targetminutes=480)
registertarget!("T24", target_T24)

"""T25 target preset:

    Targets.Trend05(leadregr=15, supportregr=60, trendregr=12*60, triggerdist=0.02f0, targetgain=0.02f0, targetminutes=480)
"""
target_T25() = Targets.Trend05(leadregr=15, supportregr=60, trendregr=12*60, triggerdist=0.02f0, targetgain=0.02f0, targetminutes=480)
registertarget!("T25", target_T25)

"""T26 target preset:

    Targets.Trend05(leadregr=60, supportregr=4*60, trendregr=3*24*60, triggerdist=0.05f0, targetgain=0.05f0, targetminutes=480)
"""
target_T26() = Targets.Trend05(leadregr=60, supportregr=4*60, trendregr=3*24*60, triggerdist=0.05f0, targetgain=0.05f0, targetminutes=480)
registertarget!("T26", target_T26)

"""T28 target preset:

    Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, calibration=true)

Calibration requests confirmation-margin and recognition-delay measurement artifacts from
training pipelines without affecting labels, the target hash or shared stores.
"""
target_T28() = Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, calibration=true)
registertarget!("T28", target_T28)

"""T29 target preset (docs/ambition.md implementation plan step 2):

    Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, entrydelay=2, roundtripfee=0.0016, calibration=true)

T28 with a fee- and delay-adjusted hit test: the first passage is measured from the entry
price 2 minutes after the labelled sample (minute loop plus order placement) and must clear
bandratio + roundtripfee (2x Bybit taker 0.08%). Open labels only survive where the gain is
achievable under realistic execution.
"""
target_T29() = Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, entrydelay=2, roundtripfee=0.0016, calibration=true)
registertarget!("T29", target_T29)

"""T30 target preset (docs/ambition.md implementation plan step 3):

    Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, entrydelay=2, roundtripfee=0.0016, confirmk=2.5, volwindow=60, calibration=true)

T29 plus the volatility-scaled confirmation gate: open labels additionally require a causal
move off the fixed anchor extreme of at least confirmk*sigma1*sqrt(age). confirmk=2.5 seeds
the 50-60% price-gate precision range of the 2026-11-30 confirmation calibration.
"""
target_T30() = Targets.Trend07(bandratio=0.01, openwindow=2*60, maxwindow=4*60, entrydelay=2, roundtripfee=0.0016, confirmk=2.5, volwindow=60, calibration=true)
registertarget!("T30", target_T30)

"""
Partitions are used by TrendDetector but RegimeTraining only uses the derived ratio of train:eval:test splits and the gap information.
"""
const PARTITION_CONFIGS = Dict{String, Function}("P02" => partitionconfig02)

"Coin sets with the epoch budget of their training, which scales with the data volume of the coin set."
const COINSET_CONFIGS = Dict{String, NamedTuple}(
    "CS00" => (coins=testcoins(), maxepochs=10),
    "CS01" => (coins=traincoins(), maxepochs=200),
    "CS02" => (coins=traincoins_v2(), maxepochs=200),
)

const DATERANGE_CONFIGS = Dict{String, NamedTuple}(
    "D00" => (startdt=DateTime("2025-01-17T20:56:00"), enddt=DateTime("2025-08-10T15:00:00")),
    "D01" => (startdt=DateTime("2017-11-17T20:56:00"), enddt=DateTime("2026-11-02T22:00:00")),
)

const MODEL_CONFIGS = Dict{String, Function}(
    "M001" => Classify.model001, "M002" => Classify.model002, "M003" => Classify.model003, "M004" => Classify.model004,
    "M005" => Classify.model005, "M006" => Classify.model006, "M007" => Classify.model007, "M008" => Classify.model008,
    "M009" => Classify.model009, "M010" => Classify.model010, "M011" => Classify.model011,
)

"""Interface for classifier presets exposing feature, target, partition, model, balancing, and variant fields."""
abstract type AbstractClassifierConfig end

"""Immutable classifier preset parameters; `classifierbasename` derives its mnemonic from these fields."""
struct ClassifierConfig <: AbstractClassifierConfig
    features::String
    targets::String
    partition::String
    model::String
    classbalancing::Bool
    variant::String
end

"Compare classifier presets by their configuration values."
Base.:(==)(left::ClassifierConfig, right::ClassifierConfig) =
    all(field -> getfield(left, field) == getfield(right, field), fieldnames(ClassifierConfig))

"""Return a classifier config from component IDs, independent of its coin set and date range."""
clconfig(features::AbstractString, targets::AbstractString, model::AbstractString; classbalancing::Bool=true, partition::AbstractString="P02", variant::AbstractString="")::ClassifierConfig =
    ClassifierConfig(String(features), String(targets), String(partition), String(model), classbalancing, String(variant))

"""Return a classifier config from registered feature, target, and model factories."""
function clconfig(features::Function, targets::Function, model::Function; classbalancing::Bool=true, partition::AbstractString="P02", variant::AbstractString="")::ClassifierConfig
    return clconfig(
        _registeredfactoryid(FEATURE_CONFIGS, features; label="features"),
        _registeredfactoryid(TARGET_CONFIGS, targets; label="targets"),
        _registeredfactoryid(MODEL_CONFIGS, model; label="model");
        classbalancing=classbalancing, partition=partition, variant=variant)
end

"Return the classifier base name `Fxx-Txx-Pxx-Mxxx-Bx[-variant]` of a classifier config."
classifierbasename(clcfg::AbstractClassifierConfig)::String = join([clcfg.features, clcfg.targets, clcfg.partition, clcfg.model, clcfg.classbalancing ? "B1" : "B0"], "-") * (isempty(clcfg.variant) ? "" : "-" * clcfg.variant)

"Return the unique classifier artifact name of a classifier config trained on `coinset` within `daterange`."
classifiername(clcfg::AbstractClassifierConfig; coinset::AbstractString, daterange::AbstractString)::String = classifierbasename(clcfg) * "-" * String(coinset) * "-" * String(daterange)

const CLASSIFIER_CONFIGS = Dict{String, ClassifierConfig}()

"Register a classifier config under its derived basename, rejecting duplicate definitions."
function registerclassifierconfig!(cfg::ClassifierConfig)
    basename = classifierbasename(cfg)
    @assert !haskey(CLASSIFIER_CONFIGS, basename) "classifier basename=$(basename) is already registered; registered=$(sort!(collect(keys(CLASSIFIER_CONFIGS))))"
    CLASSIFIER_CONFIGS[basename] = cfg
    return cfg
end

const CL_F01_T01_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T01, Classify.model002))
const CL_F01_T05_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T05, Classify.model002))
const CL_F01_T06_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T06, Classify.model002))
const CL_F03_T01_M002_B1 = registerclassifierconfig!(clconfig(trendf6config03, target_T01, Classify.model002))
const CL_F04_T01_M002_B1 = registerclassifierconfig!(clconfig(trendf6config04, target_T01, Classify.model002))
const CL_F05_T06_M002_B1 = registerclassifierconfig!(clconfig(trendf6config05, target_T06, Classify.model002))
const CL_F06_T06_M002_B1 = registerclassifierconfig!(clconfig(trendf6config06, target_T06, Classify.model002))
const CL_F07_T06_M002_B1 = registerclassifierconfig!(clconfig(trendf6config07, target_T06, Classify.model002))
const CL_F01_T07_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T07, Classify.model002))
const CL_F01_T08_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T08, Classify.model002))
const CL_F01_T09_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T09, Classify.model002))
const CL_F01_T09_M002_B0 = registerclassifierconfig!(clconfig(trendf6config01, target_T09, Classify.model002; classbalancing=false))
const CL_F01_T08_M002_B0 = registerclassifierconfig!(clconfig(trendf6config01, target_T08, Classify.model002; classbalancing=false))
const CL_F01_T10_M002_B1 = registerclassifierconfig!(clconfig(trendf6config01, target_T10, Classify.model002))
const CL_F08_T12_M002_B1 = registerclassifierconfig!(clconfig(trendf6config08, target_T12, Classify.model002))
const CL_F01_T01_M002_B0 = registerclassifierconfig!(clconfig(trendf6config01, target_T01, Classify.model002; classbalancing=false))
const CL_F09_T09_M002_B0 = registerclassifierconfig!(clconfig(trendf6config09, target_T09, Classify.model002; classbalancing=false))
const CL_F09_T09_M002_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T09, Classify.model002))
const CL_F09_T09_M011_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T09, Classify.model011))
const CL_F09_T01_M002_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T01, Classify.model002))
const CL_F09_T07_M002_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T07, Classify.model002))
const CL_F10_T14_M002_B1 = registerclassifierconfig!(clconfig(trendf6config10, target_T14, Classify.model002))
const CL_F11_T15_M002_B1 = registerclassifierconfig!(clconfig(trendf6config11, target_T15, Classify.model002))
const CL_F09_T16_M002_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T16, Classify.model002))
const CL_F09_T16_M011_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T16, Classify.model011))
const CL_F12_T17_M002_B1 = registerclassifierconfig!(clconfig(trendf6config12, target_T17, Classify.model002))
const CL_F12_T18_M002_B1 = registerclassifierconfig!(clconfig(trendf6config12, target_T18, Classify.model002))
const CL_F13_T19_M002_B1 = registerclassifierconfig!(clconfig(trendf6config13, target_T19, Classify.model002))
const CL_F14_T20_M002_B1 = registerclassifierconfig!(clconfig(trendf6config14, target_T20, Classify.model002))
const CL_F15_T21_M002_B1 = registerclassifierconfig!(clconfig(trendf6config15, target_T21, Classify.model002))
const CL_F14_T22_M002_B1 = registerclassifierconfig!(clconfig(trendf6config14, target_T22, Classify.model002))
const CL_F14_T23_M002_B1 = registerclassifierconfig!(clconfig(trendf6config14, target_T23, Classify.model002))
const CL_F09_T24_M002_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T24, Classify.model002))
const CL_F10_T25_M002_B1 = registerclassifierconfig!(clconfig(trendf6config10, target_T25, Classify.model002))
const CL_F09_T24_M008_B1 = registerclassifierconfig!(clconfig(trendf6config09, target_T24, Classify.model008))
const CL_F10_T25_M008_B1 = registerclassifierconfig!(clconfig(trendf6config10, target_T25, Classify.model008))
const CL_F16_T16_M008_B1 = registerclassifierconfig!(clconfig(trendf6config16, target_T16, Classify.model008))
const CL_F16_T09_M008_B1 = registerclassifierconfig!(clconfig(trendf6config16, target_T09, Classify.model008))
const CL_F16_T24_M008_B1 = registerclassifierconfig!(clconfig(trendf6config16, target_T24, Classify.model008))
const CL_F17_T25_M008_B1 = registerclassifierconfig!(clconfig(trendf6config17, target_T25, Classify.model008))
const CL_F18_T26_M008_B1 = registerclassifierconfig!(clconfig(trendf6config18, target_T26, Classify.model008))
const CL_F19_T24_M008_B1 = registerclassifierconfig!(clconfig(trendf6config19, target_T24, Classify.model008))
const CL_F19_T24_M009_B1 = registerclassifierconfig!(clconfig(trendf6config19, target_T24, Classify.model009))
const CL_F19_T24_M010_B1 = registerclassifierconfig!(clconfig(trendf6config19, target_T24, Classify.model010))
const CL_F19_T24_M011_B1 = registerclassifierconfig!(clconfig(trendf6config19, target_T24, Classify.model011))
const CL_F20_T25_M008_B1 = registerclassifierconfig!(clconfig(trendf6config20, target_T25, Classify.model008))
const CL_F20_T25_M011_B1 = registerclassifierconfig!(clconfig(trendf6config20, target_T25, Classify.model011))
const CL_F21_T26_M008_B1 = registerclassifierconfig!(clconfig(trendf6config21, target_T26, Classify.model008))
const CL_F21_T26_M011_B1 = registerclassifierconfig!(clconfig(trendf6config21, target_T26, Classify.model011))
const CL_F22_T28_M011_B1 = registerclassifierconfig!(clconfig(trend6config22, target_T28, Classify.model011))
const CL_F22_T29_M011_B1 = registerclassifierconfig!(clconfig(trend6config22, target_T29, Classify.model011))
const CL_F22_T30_M011_B1 = registerclassifierconfig!(clconfig(trend6config22, target_T30, Classify.model011))
const CL_F22_T09_M011_B1 = registerclassifierconfig!(clconfig(trend6config22, target_T09, Classify.model011))

"""Return a trading strategy context using a classifier and a strategy preset or registered factory."""
tsentry(configname::AbstractString, classifier::AbstractClassifierConfig, strategy::Union{AbstractStrategyConfig, Function}) =
    (configname=String(configname), classifier=classifierbasename(classifier), strategy=strategyid(strategy))

# Keys of former TrendDetector configs are kept for CLI continuity; 101-103 are the former ts001-ts003.
const TS_CONFIGS = Dict{String, NamedTuple}(cfg.configname => cfg for cfg in [
    tsentry("009", CL_F01_T01_M002_B1, strategy_S02),
    tsentry("016", CL_F01_T05_M002_B1, strategy_S02),
    tsentry("017", CL_F01_T06_M002_B1, strategy_S02),
    tsentry("018", CL_F03_T01_M002_B1, strategy_S02),
    tsentry("019", CL_F04_T01_M002_B1, strategy_S02),
    tsentry("020", CL_F05_T06_M002_B1, strategy_S02),
    tsentry("021", CL_F06_T06_M002_B1, strategy_S02),
    tsentry("022", CL_F07_T06_M002_B1, strategy_S02),
    tsentry("023", CL_F01_T07_M002_B1, strategy_S02),
    tsentry("024", CL_F01_T08_M002_B1, strategy_S02),
    tsentry("025", CL_F01_T09_M002_B1, strategy_S02),
    tsentry("025b", CL_F01_T09_M002_B0, strategy_S02),
    tsentry("025C", CL_F01_T08_M002_B0, strategy_S02),
    tsentry("025D", CL_F01_T08_M002_B0, strategy_S02),
    tsentry("025E", CL_F01_T08_M002_B0, strategy_S02),
    tsentry("026", CL_F01_T10_M002_B1, strategy_S02),
    tsentry("027", CL_F08_T12_M002_B1, strategy_S02),
    tsentry("028", CL_F01_T01_M002_B0, strategy_S02),
    tsentry("029", CL_F01_T01_M002_B0, strategy_S02),
    tsentry("030", CL_F09_T09_M002_B0, strategy_S02),
    tsentry("031", CL_F09_T09_M002_B1, strategy_S02),
    tsentry("032", CL_F09_T09_M002_B1, strategy_S02),
    tsentry("033", CL_F09_T01_M002_B1, strategy_S02),
    tsentry("034", CL_F09_T07_M002_B1, strategy_S02),
    tsentry("035", CL_F10_T14_M002_B1, strategy_S02),
    tsentry("036", CL_F11_T15_M002_B1, strategy_S02),
    tsentry("037", CL_F09_T09_M002_B1, strategy_S02),
    tsentry("038", CL_F09_T16_M002_B1, strategy_S03),
    tsentry("038b", CL_F09_T16_M002_B1, strategy_S03),
    tsentry("039", CL_F12_T17_M002_B1, strategy_S02),
    tsentry("040", CL_F12_T18_M002_B1, strategy_S02),
    tsentry("041", CL_F13_T19_M002_B1, strategy_S02),
    tsentry("042", CL_F14_T20_M002_B1, strategy_S02),
    tsentry("043", CL_F15_T21_M002_B1, strategy_S02),
    tsentry("044", CL_F14_T22_M002_B1, strategy_S02),
    tsentry("045", CL_F14_T23_M002_B1, strategy_S02),
    tsentry("046", CL_F09_T09_M002_B1, strategy_S03),  # favorite
    tsentry("047", CL_F09_T09_M002_B1, strategy_S04),
    tsentry("048", CL_F09_T09_M002_B1, strategy_S05),
    tsentry("049", CL_F09_T09_M002_B1, strategy_S06),
    tsentry("050", CL_F09_T24_M002_B1, strategy_S08),
    tsentry("051", CL_F10_T25_M002_B1, strategy_S08),
    tsentry("052", CL_F09_T24_M008_B1, strategy_S08),
    tsentry("053", CL_F10_T25_M008_B1, strategy_S08),
    tsentry("054", CL_F16_T16_M008_B1, strategy_S03),  # = 038 but with F16=F09 with normalized gradients and model008 learning rate
    tsentry("055", CL_F16_T09_M008_B1, strategy_S03),  # = 046 but with F16=F09 with normalized gradients and model008 learning rate
    tsentry("056", CL_F16_T24_M008_B1, strategy_S08),  # = 052 but with F16=F09 with normalized gradients
    tsentry("057", CL_F17_T25_M008_B1, strategy_S08),
    tsentry("058", CL_F18_T26_M008_B1, strategy_S08),

    tsentry("059", CL_F19_T24_M008_B1, strategy_S08),
    tsentry("060", CL_F20_T25_M008_B1, strategy_S08),
    tsentry("061", CL_F21_T26_M008_B1, strategy_S08),

    tsentry("062", CL_F19_T24_M011_B1, strategy_S08),  # modified 059 with SimpleChains based classifier speeding up training at same performance level

    tsentry("065", CL_F19_T24_M011_B1, strategy_S09),  # modified 062 concerning trading strategy parameters
    tsentry("066", CL_F20_T25_M011_B1, strategy_S09),  # modified 063 concerning trading strategy parameters
    tsentry("067", CL_F21_T26_M011_B1, strategy_S09),  # modified 064 concerning trading strategy parameters
    tsentry("068", CL_F09_T09_M011_B1, strategy_S09),  # modified 032 with model 011 SimpleChains and S09 strategy
    tsentry("069", CL_F09_T09_M011_B1, strategy_S10),  # modified 068 with S10 strategy
    tsentry("071", CL_F22_T28_M011_B1, strategy_S09),  # Trend07 targets using extremes regressions
    tsentry("072", CL_F22_T09_M011_B1, strategy_S09),  # F09 but with normalized gradients and additionalextremes regressions as features
    tsentry("073", CL_F22_T28_M011_B1, strategy_S11),  # == TS071 but S11 strategy with 24h commonwindow
    tsentry("074", CL_F22_T29_M011_B1, strategy_S11),  # == TS073 but T29: fee- and delay-adjusted Trend07 hit test (ambition step 2)
    tsentry("075", CL_F22_T30_M011_B1, strategy_S11),  # == TS074 but T30 adds the volatility-scaled confirmation gate (ambition step 3)

    tsentry("101", CL_F09_T16_M002_B1, strategy_S03),
    tsentry("102", CL_F09_T16_M002_B1, strategy_S07),
    tsentry("103", CL_F09_T16_M002_B1, strategy_S08),
])

#endregion Registries

#region BoundsConfig

boundstargetsconfig01(window) = Targets.Bounds01(window)

"Bounds estimator for short term limits"
boundsmk001config() = (configname="001", featconfig = boundsf6config01(5), targetconfig = boundstargetsconfig01(5), regressormodel=Classify.boundsregressor001, tradingstrategy=strategytemplate(StrategyPreset{:S02}()))

"Bounds estimator for mid term limits"
boundsmk002config() = (configname="002", featconfig = boundsf6config01(4*60), targetconfig = boundstargetsconfig01(4*60), regressormodel=Classify.boundsregressor001, tradingstrategy=strategytemplate(StrategyPreset{:S02}()))

#endregion BoundsConfig

#region Accessors

"Return the registry entry `ref` of `configs` (case insensitive) after stripping the first matching prefix of `prefixes`."
function _config_from_dict(configs::AbstractDict{String}, ref::AbstractString; label::AbstractString="config", prefixes=("",))
    raw = strip(String(ref))
    lowerraw = lowercase(raw)
    for prefix in prefixes
        if !isempty(prefix) && startswith(lowerraw, lowercase(prefix)) && (length(raw) > length(prefix))
            raw = strip(raw[(length(prefix) + 1):end])
            lowerraw = lowercase(raw)
            break
        end
    end
    matches = [key for key in keys(configs) if lowercase(key) == lowerraw]
    @assert length(matches) == 1 "unknown $(label) config ref=$(ref); available confignames=$(join(sort!(collect(keys(configs)); by=lowercase), ", "))"
    return configs[only(matches)]
end

"Return a fresh (unbased) Features006 config of the features id `featuresid`."
featureconfig(featuresid::AbstractString) = _config_from_dict(FEATURE_CONFIGS, featuresid; label="features")()
"Return the Features006 factory of the features id `featuresid`."
featurefactory(featuresid::AbstractString)::Function = _config_from_dict(FEATURE_CONFIGS, featuresid; label="features")
"Return a fresh (unbased) target config of the targets id `targetsid`."
targetconfig(targetsid::AbstractString) = _config_from_dict(TARGET_CONFIGS, targetsid; label="targets")()
"Return the partition config NamedTuple of the partition id `partitionid`."
partitionconfig(partitionid::AbstractString)::NamedTuple = _config_from_dict(PARTITION_CONFIGS, partitionid; label="partition")()
"Return the coin set `(coins, maxepochs)` of the coin set id `coinsetid`."
coinsetconfig(coinsetid::AbstractString)::NamedTuple = _config_from_dict(COINSET_CONFIGS, coinsetid; label="coinset")
"Return the date range `(startdt, enddt)` of the date range id `daterangeid`."
daterangeconfig(daterangeid::AbstractString)::NamedTuple = _config_from_dict(DATERANGE_CONFIGS, daterangeid; label="daterange")
"Return the NN model factory `(featurecount, labels, mnemonic) -> NN` of the model id `modelid`."
modelconfig(modelid::AbstractString)::Function = _config_from_dict(MODEL_CONFIGS, modelid; label="model")
"Return the StrategyConfig template (without classifier) of the strategy id `strategyid`."
strategytemplate(strategyid::AbstractString)::StrategyConfig = _config_from_dict(STRATEGY_CONFIGS, strategyid; label="strategy")()
"Return the classifier config of the classifier base name `basename`."
function classifierconfig(basename::AbstractString)::ClassifierConfig
    cfg = _config_from_dict(CLASSIFIER_CONFIGS, basename; label="classifier")
    checktargetpartition(targetconfig(cfg.targets), partitionconfig(cfg.partition).gapsize)
    return cfg
end

"""
    checktargetpartition(target, gapminutes)

Assert that the look-ahead of any `AbstractTargets` implementation does not exceed
the partition gap. Implementations without a declared horizon fail explicitly.
"""
function checktargetpartition(target::Targets.AbstractTargets, gapminutes::Integer)
    horizon = Targets.lookaheadminutes(target)
    @assert 0 < horizon <= gapminutes "target=$(Targets.configdescription(target)) lookaheadminutes=$(horizon) must be positive and <= partition gapsize=$(gapminutes)"
    return nothing
end
"Return the trading strategy context `(configname, classifier, strategy)` for `ref`."
tsconfig(ref::AbstractString)::NamedTuple = _config_from_dict(TS_CONFIGS, ref; label="trading strategy", prefixes=("tradingstrategy", "ts", "mk"))

# constructed here because the bounds factories require strategytemplate(::AbstractString) defined above
const BOUNDS_ESTIMATOR_CONFIGS = Dict{String, NamedTuple}(cfg.configname => cfg for cfg in [
    boundsmk001config(), boundsmk002config(),
])
boundsestimatorconfig(ref::AbstractString) = _config_from_dict(BOUNDS_ESTIMATOR_CONFIGS, ref; label="bounds", prefixes=("boundsestimator", "boundsmk", "bounds", "mk"))

"Coin set id used by default: test mode trains and evaluates on the artificial test coins."
defaultcoinset()::String = EnvConfig.configmode == EnvConfig.test ? "CS00" : "CS02"
"Date range id used by default: test mode uses a short recent date range."
defaultdaterange()::String = EnvConfig.configmode == EnvConfig.test ? "D00" : "D01"

"Return the hex SHA1 content hash of a canonical config description."
confighash(description::AbstractString)::String = bytes2hex(SHA.sha1(String(description)))
"Return the content hash of the features id `featuresid`."
featureshash(featuresid::AbstractString)::String = confighash(Features.configdescription(featureconfig(featuresid)))
"Return the content hash of the targets id `targetsid`."
targetshash(targetsid::AbstractString)::String = confighash(Targets.configdescription(targetconfig(targetsid)))
"Return the per-coin sets store id of a partition id and a date range id."
setsid(partitionid::AbstractString, daterangeid::AbstractString)::String = "$(partitionid)_$(daterangeid)"
"Return the canonical description of a partition and date range; explicit formatting keeps it independent of `show` methods of loaded packages."
function setsdescription(partitionid::AbstractString, daterangeid::AbstractString)::String
    p = partitionconfig(partitionid)
    dr = daterangeconfig(daterangeid)
    return "samplesets=$(join(p.samplesets, ","));partitionsize=$(p.partitionsize);gapsize=$(p.gapsize);minpartitionsize=$(p.minpartitionsize);maxpartitionsize=$(p.maxpartitionsize);startdt=$(Dates.format(dr.startdt, dateformat"yyyy-mm-ddTHH:MM:SS"));enddt=$(Dates.format(dr.enddt, dateformat"yyyy-mm-ddTHH:MM:SS"))"
end
setshash(partitionid::AbstractString, daterangeid::AbstractString)::String = confighash(setsdescription(partitionid, daterangeid))
"Return the content hash of the coin list of the coin set id `coinsetid`."
coinsethash(coinsetid::AbstractString)::String = confighash(join(coinsetconfig(coinsetid).coins, ","))

"Return the classifier labels in class index order of the classifier config `clcfg`."
classifierlabels(clcfg::AbstractClassifierConfig)::Vector{Targets.TradeLabel} = Targets.uniquelabels(targetconfig(clcfg.targets))

"Return the classifier input feature columns of the classifier config `clcfg`."
classifierfeaturecols(clcfg::AbstractClassifierConfig)::Vector{String} = Features.requestedcolumns(featureconfig(clcfg.features))

"Return the expected classifier meta data (component ids and content hashes) that identifies the trained classifier."
function classifiermeta(clcfg::AbstractClassifierConfig; coinset::AbstractString, daterange::AbstractString)::Dict{String, String}
    checktargetpartition(targetconfig(clcfg.targets), partitionconfig(clcfg.partition).gapsize)
    return Dict(
        "name" => classifiername(clcfg; coinset=coinset, daterange=daterange),
        "features" => clcfg.features, "featureshash" => featureshash(clcfg.features),
        "targets" => clcfg.targets, "targetshash" => targetshash(clcfg.targets),
        "sets" => setsid(clcfg.partition, daterange), "setshash" => setshash(clcfg.partition, daterange),
        "model" => clcfg.model, "classbalancing" => string(clcfg.classbalancing),
        "coinset" => String(coinset), "coinsethash" => coinsethash(coinset),
        "labels" => join(string.(classifierlabels(clcfg)), ","),
        "featurecols" => join(classifierfeaturecols(clcfg), ","),
    )
end

"Assert that the stored meta data of the classifier `classifiername` matches `expected`; report the artifact path, active mode and mode-selection guidance when meta data is missing."
function checkclassifiermeta(classifiername::AbstractString, expected::AbstractDict{String, String})
    stored = Classify.readmeta(classifiername)
    @assert !isnothing(stored) "classifier $(classifiername) has no meta data at $(joinpath(EnvConfig.classifierfolder(classifiername), "meta.arrow")) (mode=$(EnvConfig.configmode)). Test mode defaults to CS00/D00 and reads debug classifiers; train mode defaults to CS01/D01 and reads normal classifiers. If TrendDetector adapted the classifier in train mode, run tradesim with the train flag and the same coinset/daterange as the adaptation. In tradesim, train selects trained artifacts; it does not retrain or enable live trading. Replay coins/startdt/enddt do not select the classifier's training identity."
    mismatches = [key for key in keys(expected) if get(stored, key, "") != expected[key]]
    @assert isempty(mismatches) "classifier $(classifiername) meta data mismatch for $(mismatches): stored=$(Dict(k => get(stored, k, "") for k in mismatches)) expected=$(Dict(k => expected[k] for k in mismatches))"
    return stored
end

"Return the classifier artifact name of a trading strategy context for `coinset` and `daterange`."
tsclassifiername(tscfg::NamedTuple; coinset::AbstractString=defaultcoinset(), daterange::AbstractString=defaultdaterange())::String =
    classifiername(classifierconfig(tscfg.classifier); coinset=coinset, daterange=daterange)

"Load the adapted classifier of a classifier config after asserting its meta data."
function loadtrendclassifier(clcfg::AbstractClassifierConfig; coinset::AbstractString=defaultcoinset(), daterange::AbstractString=defaultdaterange())::Classify.TrendClassifier001
    name = classifiername(clcfg; coinset=coinset, daterange=daterange)
    checkclassifiermeta(name, classifiermeta(clcfg; coinset=coinset, daterange=daterange))
    return Classify.loadclassifier(name; featconfig=featurefactory(clcfg.features))
end

"Return a `StrategyConfig` for a trading strategy context: the strategy template of `tscfg.strategy` with the adapted classifier of `tscfg.classifier`."
function strategyconfig(tscfg::NamedTuple; coinset::AbstractString=defaultcoinset(), daterange::AbstractString=defaultdaterange())::StrategyConfig
    classifier = loadtrendclassifier(classifierconfig(tscfg.classifier); coinset=coinset, daterange=daterange)
    return _strategy_with_classifier(strategytemplate(tscfg.strategy), classifier)
end

"Return a `StrategyConfig` for a trading strategy context reference."
strategyconfig(ref::AbstractString; coinset::AbstractString=defaultcoinset(), daterange::AbstractString=defaultdaterange())::StrategyConfig =
    strategyconfig(tsconfig(ref); coinset=coinset, daterange=daterange)

"Return the source tag used when wiring a trading strategy context into Trade."
tsconfigsource(tscfg::NamedTuple; prefix::AbstractString="tradingstrategy")::String = "$(String(prefix)):$(tscfg.configname)/$(tscfg.classifier)/$(tscfg.strategy)"

#endregion Accessors
