# Moisture budget diagnostics and masked pressure-level output for SpeedyWeather runs.
# Included by run_gpu.jl. It provides three functions:
#   budget_diagnostics()          diagnostics to pass to the model (rain/snow, evaporation, moisture flux)
#   add_budget_output!(output)    writes evap, qu, qv and pw to the netCDF file
#   add_masked_3D_output!(output) writes u, v, humid, div, vor, temp with NaN below the ground

# SpeedyWeather functions used by the moisture budget code
using SpeedyWeather: @kernel, @index, launch!, LinearWorkOrder # writing loops for GPU and CPU kernels
using SpeedyWeather: pressure_thickness
using SpeedyWeather: get_prognostic_step # retrieves the value of a prognostic variable at the current time step
using SpeedyWeather: clock_increment # retrieves the model time step increment
using SpeedyWeather: OutputVariable, Grid2D # declaring new 2D fields for model to allocate
using SpeedyWeather: AbstractOutputVariable # type every netCDF output variable belongs to
using SpeedyWeather: AbstractVerticalExtrapolation, SubsurfaceMask # how pressure levels below the ground are filled

# === Moisture budget diagnostic ===
# Qu = Σₖ qₖ uₖ Δpₖ / g and Qv = Σₖ qₖ vₖ Δpₖ / g, summed over the model levels k
# (q humidity, u/v wind, Δp layer pressure thickness, g gravity).

# Column moisture flux (Qu, Qv) is in kg/m/s:
# Multiply by timestep to get accumulated flux (kg/m)
# Accumulate over the output interval e.g. 1 day which gives you kg/m/day

# New empty type which runs every timestep and only writes to variables.output
struct ColumnMoistureFlux <: AbstractDiagnostic end

# Adds two 2D fields into the simulation (qu and qv)
SpeedyWeather.variables(::ColumnMoistureFlux) = (
    OutputVariable(:qu, Grid2D(), units = "kg/m", desc = "Zonal moisture flux Σ q u Δp/g, accumulated"),
    OutputVariable(:qv, Grid2D(), units = "kg/m", desc = "Meridional moisture flux Σ q v Δp/g, accumulated"),
)

# called by the model once every time step
# fetches required fields for moisture flux calculation
# calls launch to run the moisture flux kernel
function SpeedyWeather.diagnostic!(vars, diag::ColumnMoistureFlux, model)
    ts = model.time_stepping
    u = get_prognostic_step(vars.grid.u, ts, diag)          # wind and humidity at the same time as the physics (rain, evap)
    v = get_prognostic_step(vars.grid.v, ts, diag)
    q = get_prognostic_step(vars.grid.humidity, ts, diag)
    pₛ = vars.parameterizations.surface_pressure            # [Pa]
    (; qu, qv) = vars.output
    Δt_g = convert(eltype(qu), clock_increment(ts, vars.prognostic.clock) / model.planet.gravity)  # time step [s] / g
    # loop over all grid points on CPU or GPU (same pattern as SpeedyWeather's precipitable water)
    launch!(SpeedyWeather.architecture(qu), LinearWorkOrder, size(qu), moisture_flux_kernel!,
        qu, qv, u, v, q, pₛ, model.geometry.vertical_coordinates, Δt_g)
    return nothing
end

# called after every output: start summing again from zero
function SpeedyWeather.reset_diagnostic!(vars, ::ColumnMoistureFlux, model)
    fill!(vars.output.qu, 0)
    fill!(vars.output.qv, 0)
    return nothing
end

# run the calculation on every gridpoint and then add this time step's contribution
@kernel inbounds = true function moisture_flux_kernel!(qu, qv, u, v, q, surface_pressure, coordinate, Δt_g)
    ij = @index(Global, Linear)
    pₛ = surface_pressure[ij]
    Qu = zero(eltype(qu))
    Qv = zero(eltype(qv))
    for k in 1:size(q, 2)
        qΔp = q[ij, k] * pressure_thickness(k, pₛ, coordinate)
        Qu += qΔp * u[ij, k]
        Qv += qΔp * v[ij, k]
    end
    qu[ij] += Qu * Δt_g
    qv[ij] += Qv * Δt_g
end

# Diagnostics are computed every time step and written at each output
# Add evaporation and moisture flux to the list of budget diagnostics
# note evaporation was previously a snapshot of surface humidity flux
    # now evaporation is accumulated over each output interval
budget_diagnostics() = (;
    PrecipitationDiagnostics()...,      # keep the default rain/snow/runoff accumulation
    evaporation = Accumulate(rate = :surface_humidity_flux, name = :evaporation, units = "kg/m^2",
        desc = "Evaporation (surface humidity flux) accumulated since last output"),
    moisture_flux = ColumnMoistureFlux(),
)

# === Output variables ===
# Writes a 2D field computed by the diagnostics (evap, qu, qv) to the netCDF file
@kwdef mutable struct DiagnosticOutput <: AbstractOutputVariable
    name::String
    unit::String
    long_name::String
    field::Symbol
    dims_xyzt::NTuple{4, Bool} = (true, true, false, true)
    missing_value::Float64 = NaN
    compression_level::Int = 3
    shuffle::Bool = true
    keepbits::Int = 15
end
OutputVariables.path(v::DiagnosticOutput, sim) = getfield(sim.variables.output, v.field)

# Writes a 3D field on the pressure levels, set to NaN where the level is below the ground
# (the built-in versions instead fill it from the lowest model level), used for all 3D variables
@kwdef mutable struct MaskedOutput{F} <: AbstractOutputVariable
    name::String
    unit::String
    long_name::String
    field::Symbol
    dims_xyzt::NTuple{4, Bool} = (true, true, true, true)
    missing_value::Float64 = NaN
    compression_level::Int = 3
    shuffle::Bool = true
    keepbits::Int = 7
    unscale::Bool = false          # true for vor and div: the model stores them scaled by the Earth's radius
    transform::F = identity        # unit conversion
    extrapolation::AbstractVerticalExtrapolation = SubsurfaceMask()
end
OutputVariables.path(v::MaskedOutput, sim) = getfield(sim.variables.grid, v.field)

# adds moisture flux and evaporation to the output file
# for daily outputs this will be the daily accumulated values
function add_budget_output!(output)
    add!(output, DiagnosticOutput(name="evap", unit="kg/m^2", long_name="evaporation (surface humidity flux) accumulated since last output", field=:evaporation))
    add!(output, DiagnosticOutput(name="qu", unit="kg/m", long_name="zonal column moisture flux, accumulated since last output", field=:qu))
    add!(output, DiagnosticOutput(name="qv", unit="kg/m", long_name="meridional column moisture flux, accumulated since last output", field=:qv))
    add!(output, OutputVariables.PrecipitableWater())
    return output
end

# All 3D variables with NaN below the ground (same names, so these replace the built-in versions)
function add_masked_3D_output!(output)
    add!(output, MaskedOutput(name="u", unit="m/s", long_name="zonal wind", field=:u))
    add!(output, MaskedOutput(name="v", unit="m/s", long_name="meridional wind", field=:v))
    add!(output, MaskedOutput(name="humid", unit="kg/kg", long_name="specific humidity", field=:humidity))
    add!(output, MaskedOutput(name="div", unit="s^-1", long_name="divergence", field=:divergence, keepbits=5, unscale=true))
    add!(output, MaskedOutput(name="vor", unit="s^-1", long_name="relative vorticity", field=:vorticity, keepbits=5, unscale=true))
    add!(output, MaskedOutput(name="temp", unit="degC", long_name="temperature", field=:temperature, keepbits=10,
        transform = x -> x - oftype(x, 273.15)))      # K to °C
    return output
end
