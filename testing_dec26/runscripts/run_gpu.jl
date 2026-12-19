using Pkg

Pkg.activate(expanduser("~/.julia/environments/speedy-dev"))

using SpeedyWeather

# Check active environment
println("Environment: ", Base.active_project())

# Check where SpeedyWeather is loaded from
println("SpeedyWeather source: ", pathof(SpeedyWeather))

# Check package status
Pkg.status("SpeedyWeather")

using CUDA
using RingGrids
using Statistics
using Printf
using Dates

# Moisture budget diagnostics and masked 3D output (see moisture_budget.jl in this folder)
include(joinpath(@__DIR__, "moisture_budget.jl"))

println("=== System Info ===")
println("Julia version     : $(VERSION)")
println("Threads available : $(Threads.nthreads())")
println("Time started      : $(now())")

# REMEMBER SETUP IS DIFFERENT FOR RUNNING ON THE CPU
architecture = SpeedyWeather.GPU()
spectral_grid = SpectralGrid(truncation=256, nlayers=32, architecture=architecture)

run_name = "budget_32levs_2yrs"
path="/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/budget_dec26"

# Set the pressure levels
layers = PressureLayers(spectral_grid, collect(100:100:1000) .* 100)
output = NetCDFOutput(spectral_grid, path=path, run_prefix=run_name, layers=layers, interval=Day(1))

add!(output, OutputVariables.Precipitation())
add!(output, OutputVariables.Boundary())
add!(output, OutputVariables.Radiation())
add!(output, OutputVariables.SurfaceFluxes())
add!(output, OutputVariables.Land())
add!(output, OutputVariables.Ocean())
add!(output, OutputVariables.MeanSeaLevelPressure())
add!(output, OutputVariables.SurfacePressure())
add_budget_output!(output)          # evap, qu, qv, pw
add_masked_3D_output!(output)       # u, v, humid, div, vor, temp with NaN below the ground

ocean = SeasonalOceanClimatology(spectral_grid)     # prescribed seasonal SSTs
model = PrimitiveWetModel(spectral_grid; output=output, ocean=ocean,
    diagnostics=budget_diagnostics())

sim = initialize!(model)

println("\n=== Model Initialization ===")
println("Confirmed model timestep : ", sim.model.time_stepping.Δt_millisec, " ms")
println("Output path              : $path")

println("\n=== Running Simulation ===")
println("Start time: $(now())")
@time run!(sim, period=Year(2), output=true)

println("\nEnd time: $(now())")
println("Simulation completed successfully")
