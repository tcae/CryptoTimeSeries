using Pkg
# rootpath = ".."
rootpath = joinpath(@__DIR__, "..")
if Sys.islinux()
    # rootpath = joinpath(@__DIR__, "..")
    println("Linux, rootpath: $rootpath, homepath: $(homedir())")
elseif Sys.isapple()
    # rootpath = joinpath(@__DIR__, "..")
    println("Apple, rootpath: $rootpath, homepath: $(homedir())")
elseif Sys.iswindows()
    # rootpath = joinpath(@__DIR__, "..")
    println("Windows, rootpath: $rootpath, homepath: $(homedir())")
else
    # rootpath = joinpath(@__DIR__, "..")
    println("unknown OS, rootpath: $rootpath, homepath: $(homedir())")
end
Pkg.activate(rootpath)
cd(rootpath)

println("load path: $LOAD_PATH   depot path: $DEPOT_PATH")
mypackages = ["EnvConfig", "Ohlcv", "TestOhlcv", "Features", "XchAdapter", "Targets", "Bybit", "IbkrSpot", "KrakenSpot", "KrakenFutures", "Xch", "Classify", "TSM", "TradingStrategy", "Trade"]
rootpath = "."

# Per package (in layer order): resolve and instantiate its own environment so that
# per-package manifests pick up dependency changes of lower-layer workspace packages,
# then develop it into the main environment.
for mypackage in mypackages
    folderpath = joinpath(rootpath, mypackage)
    println("resolving and instantiating package environment $folderpath")
    Pkg.activate(folderpath)
    Pkg.resolve()
    Pkg.instantiate()
    println("developing $folderpath")
    Pkg.activate(rootpath)
    Pkg.develop(path=folderpath)
end

# Resolve and instantiate once at the main level
println("resolving main environment...")
Pkg.resolve()
println("instantiating main environment...")
Pkg.instantiate()
println("garbage collecting...")
Pkg.gc()
println("✓ instantiation complete")
