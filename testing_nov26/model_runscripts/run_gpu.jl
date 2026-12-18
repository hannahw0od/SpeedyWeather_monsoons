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

println("=== System Info ===")
println("Julia version     : $(VERSION)")
println("Threads available : $(Threads.nthreads())")
println("Time started      : $(now())")

# REMEMBER SETUP IS DIFFERENT FOR RUNNING ON THE CPU
architecture = SpeedyWeather.GPU()
spectral_grid = SpectralGrid(truncation=256, nlayers=32, architecture=architecture)

run_name = "CAPE_preslev_32levs_2yrs"
path="/network/group/aopp/predict/MK001_WOOD_NDVI/sw_sims/convtests_nov26"

# Set the pressure levels
layers = PressureLayers(spectral_grid, collect(100:100:1000) .* 100)
output = NetCDFOutput(spectral_grid, path=path, run_prefix=run_name, layers=layers, interval=Hour(6))

add!(output, OutputVariables.Divergence())
add!(output, OutputVariables.Vorticity())
add!(output, OutputVariables.Precipitation())
add!(output, OutputVariables.ConvectionDiagnostics())
add!(output, OutputVariables.Boundary())
add!(output, OutputVariables.Radiation())
add!(output, OutputVariables.SurfaceFluxes())
add!(output, OutputVariables.Land())
add!(output, OutputVariables.Ocean())
add!(output, OutputVariables.LandSeaMask())
add!(output, OutputVariables.Humidity())
add!(output, OutputVariables.Temperature())

convection = BettsMillerConvection(spectral_grid; CAPE_diagnostics = true)
model = PrimitiveWetModel(spectral_grid; output=output, convection=convection)
model.output.interval = Second(21600)   # <— controlled by run configuration cell

sim = initialize!(model)

println("\n=== Model Initialization ===")
println("Confirmed model timestep : ", sim.model.time_stepping.Δt_millisec, " ms")
println("Output path              : $path")

println("\n=== Running Simulation ===")
println("Start time: $(now())")
@time run!(sim, period=Year(2), output=true)

println("\nEnd time: $(now())")
println("Simulation completed successfully")