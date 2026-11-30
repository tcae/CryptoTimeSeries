using Test, Dates, DataFrames
import Classify, Features, Targets

"""Build a minute prediction table row block of one target with the given predicted labels."""
function predictionblock(start::DateTime, target::Targets.TradeLabel,
        predicted::AbstractVector{Targets.TradeLabel}, blockid::Int)::DataFrame
    return DataFrame(opentime=start .+ Minute.(0:length(predicted)-1),
        blockid=fill(blockid, length(predicted)),
        label=collect(predicted), target=fill(target, length(predicted)))
end

@testset "recognition delay events" begin
    maxwindow = 10
    volwindow = 3
    start = DateTime(2025)
    n = 120
    pivots = [100.0 + 0.1 * ix + 0.01 * sin(2.1 * ix) for ix in 1:n]  # rising, nonconstant returns
    ohlcvtimes = start .+ Minute.(0:n-1)
    sigma = Features.minutesigma(ohlcvtimes, pivots, volwindow)

    allclose, longopen, shortopen = Targets.allclose, Targets.longopen, Targets.shortopen
    rows = vcat(
        # clean long onset at minute 30, recognized with delay 2 within a 5 minute run
        predictionblock(start + Minute(29), allclose, [allclose], 1),
        predictionblock(start + Minute(30), longopen, [allclose, allclose, longopen, allclose, longopen], 1),
        # clean short onset at minute 40, immediate recognition (delay 0)
        predictionblock(start + Minute(39), allclose, [allclose], 1),
        predictionblock(start + Minute(40), shortopen, [shortopen, allclose], 1),
        # clean long onset at minute 50, never recognized (right-censored at run end)
        predictionblock(start + Minute(49), allclose, [allclose], 1),
        predictionblock(start + Minute(50), longopen, [allclose, allclose, allclose], 1),
        # start-censored onset behind a sample gap at minute 70, despite matching prediction
        predictionblock(start + Minute(70), longopen, [longopen, longopen], 1),
        # start-censored onset at a block boundary at minute 80 (contiguous minutes)
        predictionblock(start + Minute(79), allclose, [allclose], 1),
        predictionblock(start + Minute(80), shortopen, [shortopen], 2),
    )
    events = Classify.recognitionevents()
    Classify.recognitionevents!(events, "TST", rows, ohlcvtimes, pivots, sigma, maxwindow)
    @test nrow(events) == 5

    cleanlong = events[1, :]
    @test (cleanlong.side, cleanlong.censoredstart, cleanlong.recognized) == ("long", false, true)
    @test cleanlong.onsettime == start + Minute(30)
    @test cleanlong.runminutes == 5
    @test cleanlong.delayminutes == 2
    recognitionix = 33  # minute 32 => OHLCV row 33
    onsetix = 31
    @test isapprox(cleanlong.onsetmove, (pivots[recognitionix] - pivots[onsetix]) / pivots[onsetix]; rtol=1e-12)
    anchorix = onsetix - maxwindow + 1  # rising pivots: trailing window minimum is its first sample
    @test isapprox(cleanlong.anchormove, (pivots[recognitionix] - pivots[anchorix]) / pivots[anchorix]; rtol=1e-12)
    @test cleanlong.anchorelapsed == recognitionix - anchorix
    @test isapprox(cleanlong.kvalue,
        cleanlong.anchormove / (sigma[anchorix] * sqrt(cleanlong.anchorelapsed)); rtol=1e-12)

    cleanshort = events[2, :]
    @test (cleanshort.side, cleanshort.censoredstart, cleanshort.recognized) == ("short", false, true)
    @test cleanshort.delayminutes == 0
    @test cleanshort.runminutes == 2
    # rising prices: the trailing maximum is the onset sample itself, recognized immediately
    @test cleanshort.anchormove == 0.0
    @test cleanshort.anchorelapsed == 0
    @test ismissing(cleanshort.kvalue)

    unrecognized = events[3, :]
    @test (unrecognized.side, unrecognized.censoredstart, unrecognized.recognized) == ("long", false, false)
    @test ismissing(unrecognized.delayminutes) && ismissing(unrecognized.kvalue)

    gapcensored = events[4, :]
    @test (gapcensored.side, gapcensored.censoredstart, gapcensored.recognized) == ("long", true, false)
    @test gapcensored.runminutes == 2

    blockcensored = events[5, :]
    @test (blockcensored.side, blockcensored.censoredstart, blockcensored.recognized) == ("short", true, false)

    summary = Classify.recognitionsummary(events)
    both = only(filter(row -> row.side == "both", summary))
    @test (both.onsets, both.censoredstarts, both.recognized) == (3, 2, 2)
    @test isapprox(both.recognizedshare, 2 / 3; rtol=1e-12)
    @test both.delaymean == 1.0
    @test both.delayp50 == 1.0
    long = only(filter(row -> row.side == "long", summary))
    @test (long.onsets, long.recognized) == (2, 1)
    @test long.delayp50 == 2.0

    unsorted = sort(rows, :opentime; rev=true)
    @test_throws AssertionError Classify.recognitionevents!(Classify.recognitionevents(),
        "TST", unsorted, ohlcvtimes, pivots, sigma, maxwindow)
    @test_throws AssertionError Classify.recognitionevents!(Classify.recognitionevents(),
        "TST", rows, ohlcvtimes, pivots, sigma[1:end-1], maxwindow)
end
