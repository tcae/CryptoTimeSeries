using Test, Dates, DataFrames
import Targets, Features

"""Independent enumeration of all bounce events of one contiguous price sequence."""
function referencebounces(prices::AbstractVector; bandratio::Real, maxwindow::Int, volwindow::Int)
    sigma = Features.rollingsigma(prices, volwindow)
    events = NamedTuple[]
    skipped = [0, 0]
    censored = [0, 0]
    for m in 2:(length(prices)-1)
        islong = (prices[m] < prices[m-1]) && (prices[m] <= prices[m+1])
        isshort = (prices[m] > prices[m-1]) && (prices[m] >= prices[m+1])
        (islong || isshort) || continue
        sideix = islong ? 1 : 2
        if !(isfinite(sigma[m]) && sigma[m] > 0.0)
            skipped[sideix] += 1
            continue
        end
        direction = islong ? 1.0 : -1.0
        moves = Float64[]
        outcome = "timeout"
        lastix = min(m + maxwindow, length(prices))
        for t in (m+1):lastix
            move = direction * (prices[t] - prices[m]) / prices[m]
            if move <= 0.0
                outcome = "false"
                break
            end
            push!(moves, move)
            if move >= bandratio
                outcome = "true"
                break
            end
        end
        if outcome == "timeout" && lastix < m + maxwindow
            censored[sideix] += 1
            continue
        end
        kmax = isempty(moves) ? 0.0 :
            maximum(moves[t] / (sigma[m] * sqrt(t)) for t in eachindex(moves))
        push!(events, (; sideix, outcome, maxmove=isempty(moves) ? 0.0 : maximum(moves), kmax))
    end
    return (; events, skipped, censored)
end

"""Count the reference events of one side selection confirmed at `threshold` of `field`."""
function referenceconfirmed(events, sideixs, field::Symbol, threshold::Float64, outcomes)
    return count(event -> (event.sideix in sideixs) && (event.outcome in outcomes) &&
        (getproperty(event, field) >= threshold || threshold == 0.0), events)
end

@testset "Trend07 bounce calibration" begin
    bandratio = 0.01
    maxwindow = 30
    volwindow = 3
    # deterministic multi-frequency price path with true reversals, false bounces and timeouts
    prices = [100.0 + 2.0 * sin(0.21 * ix) + 0.7 * sin(1.3 * ix) + 0.2 * sin(3.7 * ix) for ix in 1:400]
    times = DateTime(2025) .+ Minute.(0:length(prices)-1)

    @testset "statistics match the independent reference" begin
        stats = Targets.BounceStatistics(bandratio; maxwindow, volwindow)
        Targets.addbounces!(stats, times, prices)
        reference = referencebounces(prices; bandratio, maxwindow, volwindow)
        @test !isempty(reference.events)
        @test stats.skipped == reference.skipped
        @test stats.censored == reference.censored
        counts = Targets.bouncecounts(stats)
        for (sideix, side) in enumerate(Targets.BOUNCESIDES)
            row = only(filter(r -> r.side == side, counts))
            for (column, outcome) in zip((:truecount, :falsecount, :timeoutcount), Targets.BOUNCEOUTCOMES)
                @test row[column] == count(e -> e.sideix == sideix && e.outcome == outcome, reference.events)
            end
        end
        curves = Targets.precisioncurves(stats; fee=0.0)
        scopes = Dict("long" => (1,), "short" => (2,), "both" => (1, 2))
        for row in eachrow(curves)
            sideixs = scopes[row.side]
            field = row.kind == "absolute" ? :maxmove : :kmax
            ctrue = referenceconfirmed(reference.events, sideixs, field, row.threshold, ("true",))
            cfalse = referenceconfirmed(reference.events, sideixs, field, row.threshold, ("false", "timeout"))
            # histogram bin resolution: counts agree exactly on bin-edge thresholds
            @test row.confirmedtrue == ctrue
            @test row.confirmedfalse == cfalse
            confirmed = ctrue + cfalse
            @test row.precision == (confirmed > 0 ? ctrue / confirmed : 0.0)
            if row.kind == "absolute"
                @test isapprox(row.expectednet,
                    row.precision * (bandratio - row.threshold) - (1.0 - row.precision) * row.threshold; atol=1e-12)
            else
                @test ismissing(row.expectednet)
            end
        end
    end

    @testset "gap splitting and accumulator merge" begin
        half = div(length(prices), 2)
        gappedtimes = vcat(times[1:half], times[(half+1):end] .+ Minute(10))
        gapped = Targets.BounceStatistics(bandratio; maxwindow, volwindow)
        Targets.addbounces!(gapped, gappedtimes, prices)
        merged = Targets.BounceStatistics(bandratio; maxwindow, volwindow)
        Targets.addbounces!(merged, times[1:half], prices[1:half])
        part = Targets.BounceStatistics(bandratio; maxwindow, volwindow)
        Targets.addbounces!(part, times[(half+1):end], prices[(half+1):end])
        Targets.addstatistics!(merged, part)
        @test merged.abshist == gapped.abshist
        @test merged.khist == gapped.khist
        @test merged.skipped == gapped.skipped
        @test merged.censored == gapped.censored
        other = Targets.BounceStatistics(bandratio; maxwindow=maxwindow + 1, volwindow)
        @test_throws AssertionError Targets.addstatistics!(merged, other)
    end

    @testset "calibration request flag is identity neutral" begin
        plain = Targets.Trend07(openwindow=10, maxwindow=20)
        flagged = Targets.Trend07(openwindow=10, maxwindow=20, calibration=true)
        @test !plain.calibration && flagged.calibration
        @test Targets.configdescription(plain) == Targets.configdescription(flagged)
        @test Targets.describe(plain) == Targets.describe(flagged)
    end

    @testset "parameter validation and threshold lookup" begin        @test_throws AssertionError Targets.BounceStatistics(0.0; maxwindow, volwindow)
        @test_throws AssertionError Targets.BounceStatistics(bandratio; maxwindow=1, volwindow)
        @test_throws AssertionError Targets.BounceStatistics(bandratio; maxwindow, volwindow=maxwindow + 1)
        stats = Targets.BounceStatistics(bandratio; maxwindow, volwindow)
        Targets.addbounces!(stats, times, prices)
        @test_throws AssertionError Targets.precisioncurves(stats; fee=bandratio)
        curves = Targets.precisioncurves(stats)
        base = only(filter(row -> row.side == "both" && row.kind == "absolute" && row.threshold == 0.0, curves))
        threshold = Targets.confirmationthreshold(curves, "both", "absolute", base.precision)
        @test threshold == 0.0  # base precision is reached immediately
        @test isnothing(Targets.confirmationthreshold(curves, "both", "absolute", 1.1))
        @test_throws AssertionError Targets.confirmationthreshold(curves, "unknown", "absolute", 0.5)
    end
end
