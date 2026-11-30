
module ClassifyTest
using CategoricalArrays
using CategoricalDistributions, StatisticalMeasures
import CategoricalDistributions:classes
using Dates, DataFrames
using Test
using Classify, Features, Targets
using Ohlcv

include("setpartitions_test.jl")
include("setsstore_test.jl")
include("storage_format_test.jl")
include("adaptnn_reinforce_test.jl")
include("nnconverged_test.jl")
include("simplechains_test.jl")
include("simplechains_batchnorm_test.jl")
include("evaltraining_test.jl")
include("compactbatch_test.jl")
include("signalmetrics_test.jl")
include("classifierstore_test.jl")
include("recognitiondelay_test.jl")

for optional_test in ("lstm_contract_test.jl", "lstm_phase2_training_test.jl")
	optional_path = joinpath(@__DIR__, optional_test)
	if isfile(optional_path)
		include(optional_test)
	else
		println("Skipping optional test file: $(optional_test)")
	end
end


@testset "Classify tests" begin

# y = categorical(["X", "O", "X", "X", "O", "X", "X", "O", "O", "X"], ordered=true)
y = categorical(["O", "X", "O", "O", "X", "O", "O", "X", "X", "O"], ordered=true)
# probabilistic predictions:
# X_probs = [0.3, 0.2, 0.4, 0.9, 0.1, 0.4, 0.5, 0.2, 0.8, 0.7]
X_probs = [0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1, 0.9]
# X_probs = [0.1, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.9, 0.9, 0.1]
ŷ = UnivariateFinite(["X", "O"], X_probs, augment=true, pool=y)
score = auc(ŷ, y)
println("auc=$score")
df = DataFrame(String(classes(ŷ)[1]) => pdf(ŷ, classes(ŷ))[:, 1], String(classes(ŷ)[2]) => pdf(ŷ, classes(ŷ))[:, 2], "truth" => y)
# println("classes=$(classes(ŷ)) pdf=$(pdf(ŷ, classes(ŷ)))")
println(df)

@test Classify.score2bin(0.95, 10) == 10
@test Classify.score2bin(1.15, 10) == 10
@test Classify.score2bin(0.55, 10) == 6
@test Classify.score2bin(0.05, 10) == 1
@test Classify.score2bin(0.0, 10) == 1
@test Classify.score2bin(-0.05, 10) == 1

end;

end;  # module