using Test
using DataFrames
using Dates
using TSM
using TradingStrategy
using Targets
using Xch

function init_trade_columns!(tdf::DataFrame)
    if :lo_amount ∉ propertynames(tdf)
        tdf[!, :lo_amount] = fill(0f0, nrow(tdf))
    end
    if :lc_amount ∉ propertynames(tdf)
        tdf[!, :lc_amount] = fill(0f0, nrow(tdf))
    end
    if :so_amount ∉ propertynames(tdf)
        tdf[!, :so_amount] = fill(0f0, nrow(tdf))
    end
    if :sc_amount ∉ propertynames(tdf)
        tdf[!, :sc_amount] = fill(0f0, nrow(tdf))
    end
    return tdf
end

function init_strategy_columns!(tdf::DataFrame)
    for contributor in TSM.tradesdf_all_contributors()
        contributor(tdf)
    end
    init_trade_columns!(tdf)
    return tdf
end

function test_strategy(; minpricedelta=0f0)
    return TradingStrategy.StrategyConfig(algorithmconfig=TradingStrategy.GainLimitReversalConfig(
        openthreshold=0.6f0, buygain=0.001f0, sellgain=0.01f0,
        maxwindow=4 * 60, minpricedelta=minpricedelta,
    ))
end

run_gain_limit_reversal!(strategy, cols, ix) = TradingStrategy.gain_limit_reversal!(strategy.algorithmconfig, strategy.classifier, cols, ix)

@testset "gain_limit_reversal direction" begin
    @testset "long signal encodes long guidance" begin
        tdf = DataFrame(
            opentime=[DateTime(2026, 1, 1, 0, 0)],
            high=Float32[101f0],
            low=Float32[99f0],
            close=Float32[100f0],
            label=TradeLabel[longopen],
            score=Float32[0.9f0],
        )
        init_strategy_columns!(tdf)
        run_gain_limit_reversal!(
            test_strategy(),
            tcols(tdf),
            1,
        )
        @test tdf[1, :label] == longopen
        @test isapprox(tdf[1, :lo_limit], 99.9f0; atol=1f-4)
        @test isapprox(tdf[1, :lc_limit], 101f0; atol=1f-4)
        @test tdf[1, :so_limit] == 0f0
    end

    @testset "short signal encodes short guidance" begin
        tdf = DataFrame(
            opentime=[DateTime(2026, 1, 1, 0, 0)],
            high=Float32[101f0],
            low=Float32[99f0],
            close=Float32[100f0],
            label=TradeLabel[shortopen],
            score=Float32[0.9f0],
        )
        init_strategy_columns!(tdf)
        run_gain_limit_reversal!(
            test_strategy(),
            tcols(tdf),
            1,
        )
        @test tdf[1, :label] == shortopen
        @test isapprox(tdf[1, :so_limit], 100.1f0; atol=1f-4)
        @test isapprox(tdf[1, :sc_limit], 99f0; atol=1f-4)
        @test tdf[1, :lo_limit] == 0f0
    end

    @testset "pricedelta gating keeps limits unchanged below threshold" begin
        tdf = DataFrame(
            opentime=[DateTime(2026, 1, 1, 0, 0), DateTime(2026, 1, 1, 0, 1)],
            high=Float32[101f0, 101f0],
            low=Float32[99f0, 99f0],
            close=Float32[100f0, 100.02f0],
            label=TradeLabel[longopen, longopen],
            score=Float32[0.9f0, 0.9f0],
        )
        init_strategy_columns!(tdf)
        run_gain_limit_reversal!(
            test_strategy(minpricedelta=0.01f0),
            tcols(tdf),
            1,
        )
        run_gain_limit_reversal!(
            test_strategy(minpricedelta=0.01f0),
            tcols(tdf),
            2,
        )
        @test isapprox(tdf[2, :lo_limit], tdf[1, :lo_limit]; atol=1f-6)
        @test isapprox(tdf[2, :lc_limit], tdf[1, :lc_limit]; atol=1f-6)
    end

    @testset "long to short reversal keeps close before open" begin
        tdf = DataFrame(
            opentime=[DateTime(2026, 1, 1, 0, 0), DateTime(2026, 1, 1, 0, 1)],
            high=Float32[101f0, 101f0],
            low=Float32[99f0, 99f0],
            close=Float32[100f0, 100f0],
            label=TradeLabel[ignore, ignore],
            score=Float32[0.9f0, 0.9f0],
        )
        init_strategy_columns!(tdf)
        tdf[1, :lp_amount] = 100f0
        tdf[1, :lol_pavg] = 100f0
        tdf[1, :lastopentrade] = tdf[1, :opentime]
        tdf[1, :so_amount] = 100f0
        tdf[1, :so_limit] = 100.5f0
        tdf[1, :lc_limit] = 101f0
        TradingStrategy._rowtakeover!(TSM.TradesColumns(tdf), 2)
        run_gain_limit_reversal!(test_strategy(), tcols(tdf), 2)
        @test tdf[2, :lc_limit] <= tdf[2, :so_limit]
        TradingStrategy._validate_row_consistency(tcols(tdf), 2)
    end

    @testset "short to long reversal keeps close before open" begin
        tdf = DataFrame(
            opentime=[DateTime(2026, 1, 1, 0, 0), DateTime(2026, 1, 1, 0, 1)],
            high=Float32[101f0, 101f0],
            low=Float32[99f0, 99f0],
            close=Float32[100f0, 100f0],
            label=TradeLabel[ignore, ignore],
            score=Float32[0.9f0, 0.9f0],
        )
        init_strategy_columns!(tdf)
        tdf[1, :sp_amount] = 100f0
        tdf[1, :sol_pavg] = 100f0
        tdf[1, :lastopentrade] = tdf[1, :opentime]
        tdf[1, :lo_amount] = 100f0
        tdf[1, :lo_limit] = 99.5f0
        tdf[1, :sc_limit] = 99f0
        TradingStrategy._rowtakeover!(TSM.TradesColumns(tdf), 2)
        run_gain_limit_reversal!(test_strategy(), tcols(tdf), 2)
        @test tdf[2, :sc_limit] >= tdf[2, :lo_limit]
        TradingStrategy._validate_row_consistency(tcols(tdf), 2)
    end
end

"""Build a one-row Trades probe with full schema for trigger marking tests."""
function trigger_probe(label::TradeLabel, score::Float32)
    tdf = DataFrame(
        opentime=[DateTime(2026, 1, 1, 12, 0)],
        high=Float32[101f0],
        low=Float32[99f0],
        close=Float32[100f0],
        label=TradeLabel[label],
        score=Float32[score],
    )
    init_strategy_columns!(tdf)
    return tdf
end

@testset "gain_limit_reversal triggered marking" begin
    @testset "open branches mark their condition" begin
        for (label, score, expected) in (
            (longopen, 0.9f0, TradingStrategy.TRIGGER_GLR_LONGOPEN),
            (longopen, 0.3f0, TradingStrategy.TRIGGER_GLR_LONGBELOWTHRESHOLD),
            (shortopen, 0.9f0, TradingStrategy.TRIGGER_GLR_SHORTOPEN),
            (shortopen, 0.3f0, TradingStrategy.TRIGGER_GLR_SHORTBELOWTHRESHOLD),
        )
            tdf = trigger_probe(label, score)
            run_gain_limit_reversal!(test_strategy(), tcols(tdf), 1)
            @test String(tdf[1, :triggered]) == expected
        end
    end

    @testset "untriggered row keeps the none default" begin
        tdf = trigger_probe(ignore, 0.9f0)
        run_gain_limit_reversal!(test_strategy(), tcols(tdf), 1)
        @test String(tdf[1, :triggered]) == TradingStrategy.TRIGGER_NONE
    end

    @testset "aged close triggers require a changed take-profit limit" begin
        for (label, amount, limit, stop, oldlimit, newlimit, trigger) in (
            (longhold, :lp_amount, :lc_limit, :lcsl_limit, 110f0, 101f0, TradingStrategy.TRIGGER_GLR_AGEDLONGCLOSE),
            (shorthold, :sp_amount, :sc_limit, :scsl_limit, 90f0, 99f0, TradingStrategy.TRIGGER_GLR_AGEDSHORTCLOSE),
        )
            for case in (:changed, :threshold, :stop, :notaged)
                dt = DateTime(2026, 1, 1, 12)
                tdf = DataFrame(
                    opentime=[dt - Minute(1), dt],
                    high=Float32[101f0, 101f0], low=Float32[99f0, 99f0], close=Float32[100f0, 100f0],
                    label=TradeLabel[ignore, label], score=Float32[0.9f0, 0.9f0],
                )
                init_strategy_columns!(tdf)
                tdf[2, amount] = 1f0
                tdf[1, limit] = case === :threshold ? (label == longhold ? 102f0 : 98f0) : oldlimit
                tdf[1, stop] = case === :stop ? (label == longhold ? 102f0 : 98f0) : 0f0
                tdf[2, :lastopentrade] = dt - Minute(case === :notaged ? 1 : 300)
                strategy = test_strategy(minpricedelta=case === :threshold ? 0.02f0 : 0f0)
                TradingStrategy.marktrigger!(tcols(tdf), 2, "previous_trigger")
                run_gain_limit_reversal!(strategy, tcols(tdf), 2)
                @test tdf[2, limit] == (case === :changed ? newlimit : tdf[1, limit])
                @test String(tdf[2, :triggered]) == (case === :changed ? trigger : "previous_trigger")
            end
        end
    end

    @testset "last changed aged close wins" begin
        tdf = trigger_probe(ignore, 0.9f0)
        tdf[1, :lp_amount] = 1f0
        tdf[1, :sp_amount] = 1f0
        tdf[1, :lc_limit] = 110f0
        tdf[1, :sc_limit] = 90f0
        tdf[1, :lastopentrade] = tdf[1, :opentime] - Minute(300)
        TradingStrategy._refresh_close_limits!(test_strategy().algorithmconfig, tcols(tdf), 1)
        @test tdf[1, :lc_limit] == 101f0
        @test tdf[1, :sc_limit] == 99f0
        @test String(tdf[1, :triggered]) == TradingStrategy.TRIGGER_GLR_AGEDSHORTCLOSE
    end

    @testset "ratchet and combined close triggers" begin
        cfg = TradingStrategy.GainLimitReversalConfig(
            maxwindow=240, makerfee=0.01f0, stoploss=0.05f0, minpricedelta=0f0)
        for (label, amount, pavg, limit, stop, oldclose, oldstop, ratchetedstop, ratchet, combined) in (
            (longhold, :lp_amount, :lol_pavg, :lc_limit, :lcsl_limit, 110f0, 95f0, 101f0,
                TradingStrategy.TRIGGER_GLR_LONGRATCHET, TradingStrategy.TRIGGER_GLR_LONGCLOSERATCHET),
            (shorthold, :sp_amount, :sol_pavg, :sc_limit, :scsl_limit, 90f0, 105f0, 99f0,
                TradingStrategy.TRIGGER_GLR_SHORTRATCHET, TradingStrategy.TRIGGER_GLR_SHORTCLOSERATCHET),
        )
            for case in (:ratchet, :stage2, :combined, :unchanged, :baseonly)
                dt = DateTime(2026, 1, 1, 12)
                long = label == longhold
                high, low, close = if case === :baseonly
                    (100f0, 100f0, 100f0)
                elseif long
                    case === :stage2 ? (104f0, 103.5f0, 103.8f0) : (104f0, 102.5f0, 103f0)
                else
                    case === :stage2 ? (96.5f0, 96f0, 96.2f0) : (97.5f0, 96f0, 97f0)
                end
                tdf = DataFrame(
                    opentime=[dt - Minute(1), dt],
                    high=Float32[high, high], low=Float32[low, low], close=Float32[close, close],
                    label=TradeLabel[ignore, label], score=Float32[0.9f0, 0.9f0],
                )
                init_strategy_columns!(tdf)
                tdf[2, amount] = 1f0
                tdf[2, pavg] = 100f0
                tdf[1, limit] = oldclose
                tdf[1, stop] = case === :unchanged ? ratchetedstop :
                    case === :baseonly ? (long ? 94f0 : 106f0) : oldstop
                tdf[2, :lastopentrade] = dt - Minute(case === :combined ? 300 : 1)
                TradingStrategy.marktrigger!(tcols(tdf), 2, "previous_trigger")
                TradingStrategy.gain_limit_reversal!(cfg, nothing, tcols(tdf), 2)
                expected = case in (:ratchet, :stage2) ? ratchet : case === :combined ? combined : "previous_trigger"
                @test String(tdf[2, :triggered]) == expected
                @test tdf[2, limit] == (case === :combined ? (long ? high : low) : oldclose)
                expectedstop = case === :baseonly ? (long ? 95f0 : 105f0) :
                    case === :stage2 ? (long ? 102f0 : 98f0) : ratchetedstop
                @test tdf[2, stop] ≈ expectedstop
            end
        end
    end

    @testset "ratchet records an open-branch bracket update" begin
        tdf = trigger_probe(shortopen, 0.9f0)
        tdf[1, :sp_amount] = 1f0
        tdf[1, :sol_pavg] = 100f0
        tdf[1, :high] = 97.5f0
        tdf[1, :low] = 96f0
        tdf[1, :close] = 97f0
        cfg = TradingStrategy.GainLimitReversalConfig(makerfee=0.01f0)
        TradingStrategy.gain_limit_reversal!(cfg, nothing, tcols(tdf), 1)
        @test tdf[1, :scsl_limit] ≈ 99f0
        @test String(tdf[1, :triggered]) == TradingStrategy.TRIGGER_GLR_SHORTCLOSERATCHET
    end

    @testset "regression gate veto marks gate blocked" begin
        cfg = TradingStrategy.GainLimitReversalBelowRegressionConfig(
            gainlimit=TradingStrategy.GainLimitReversalConfig(openthreshold=0.6f0),
            triggerdist=0.01f0, triggerregrwindow=240, trendregrwindow=0, trendgainthreshold=0f0,
        )

        tdf = trigger_probe(longopen, 0.9f0)
        TradingStrategy._applyregressiongates!(cfg, nothing, tcols(tdf), 1, 0.1f0, nothing)
        @test tdf[1, :label] == longhold
        @test String(tdf[1, :triggered]) == TradingStrategy.TRIGGER_GLRBR_LONGGATEBLOCKED

        tdf = trigger_probe(shortopen, 0.9f0)
        TradingStrategy._applyregressiongates!(cfg, nothing, tcols(tdf), 1, -0.1f0, nothing)
        @test tdf[1, :label] == shorthold
        @test String(tdf[1, :triggered]) == TradingStrategy.TRIGGER_GLRBR_SHORTGATEBLOCKED
    end
end
