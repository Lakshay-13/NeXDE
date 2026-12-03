# NeuralPDE.jl 7.5's symbolic discretization and Enzyme AD on shared Float64 clouds.
const LAUNCH = time_ns()

using ADTypes: AutoEnzyme
using DomainSets: Interval
using Enzyme
using JSON3
using LinearAlgebra
using Lux: Chain, Dense
using ModelingToolkit
using NeuralPDE
using Optimisers
using Random: Xoshiro
using SymbolicIndexingInterface: getp

base_tanh(x) = tanh(x)
elapsed() = (time_ns() - LAUNCH) / 1e9

function run_case(name, request_path, gradient_path, updates)
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Julia must use one thread")
    pkgversion(NeuralPDE) == v"7.5.0" || error("requires NeuralPDE 7.5.0")
    @parameters x y
    @variables u(..)
    du_x, du_y = Differential(x), Differential(y)
    if name == "poisson2d"
        equation = (du_x^2)(u(x, y)) + (du_y^2)(u(x, y)) ~ -2*pi^2*sin(pi*x)*sin(pi*y)
        boundaries = [u(0., y) ~ 0., u(1., y) ~ 0., u(x, 0.) ~ 0., u(x, 1.) ~ 0.]
        points = 1024
    elseif name == "heat1d-large"
        equation = du_y(u(x, y)) - (du_x^2)(u(x, y))/pi^2 ~ 0.
        boundaries = [u(0., y) ~ 0., u(1., y) ~ 0., u(x, 0.) ~ sin(pi*x)]
        points = 4096
    else
        error("unsupported NeuralPDE benchmark case")
    end
    @named system = PDESystem(equation, boundaries, [x ∈ Interval(0., 1.), y ∈ Interval(0., 1.)], [x, y], [u(x,y)])
    model = Chain(Dense(2, 32, base_tanh), Dense(32, 32, base_tanh), Dense(32, 1))
    bcs = points ÷ 12
    inputs, boundaries_data, holdout, truth, theta = open(request_path, "r") do file
        input_cloud = read!(file, Matrix{Float64}(undef, 2, points))
        faces = [read!(file, Matrix{Float64}(undef, 2, bcs)) for _ in boundaries]
        queries = read!(file, Matrix{Float64}(undef, 2, 48^2))
        known = read!(file, Vector{Float64}(undef, 48^2))
        init = read!(file, Vector{Float64}(undef, 2*32 + 32 + 32*32 + 32 + 32 + 1))
        eof(file) || error("unexpected payload data")
        input_cloud, faces, queries, known, init
    end
    discretization = PhysicsInformedNN(model, StochasticTraining(points; bcs_points=bcs);
        init_params=theta, derivative=EnzymeForwardDerivative(), rng=Xoshiro(1))
    problem = discretize(system, discretization; adtype=AutoEnzyme(), weights=[1.; fill(10., length(boundaries))])
    metadata = pinn_metadata(problem)
    all_clouds = [inputs]  # PDE followed by the boundary clouds in equation order.
    append!(all_clouds, boundaries_data)
    length(metadata.blocks) == length(all_clouds) || error("shared cloud count mismatch")
    for (block, cloud) in zip(metadata.blocks, all_clouds)
        block.xs === nothing && error("expected a nonempty spatial sampling block")
        sampled = getp(problem, block.xs)(problem)
        exact = cloud[block.ivpos, :]
        size(sampled) == size(exact) || error("shared cloud shape mismatch: $(size(sampled)) vs $(size(exact))")
        copyto!(sampled, exact)
    end
    model_call = NeuralPDE.getdefault(only(metadata.networks).NN)
    objective(p) = problem.f(p, problem.p)
    parameters = copy(problem.u0)
    gradient = zero(parameters)

    function differentiate!()
        fill!(gradient, 0.)
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(objective), Enzyme.Active, Enzyme.Duplicated(parameters, gradient))
        return nothing
    end

    initial = objective(parameters)
    differentiate!()
    isfinite(initial) && all(isfinite, gradient) || error("nonfinite initial objective")
    initial_gradient = copy(gradient)
    state = Optimisers.setup(Optimisers.Adam(0.003), parameters)
    setup = elapsed()
    times, validation, hit = Float64[], [], nothing
    cursor = 0
    tolerance = name == "poisson2d" ? .05 : .04
    training_rates = Dict(0 => .003, 1000 => .00075, 1300 => .0002)
    while cursor < updates
        haskey(training_rates, cursor) && Optimisers.adjust!(state, training_rates[cursor])
        block = min(updates-cursor, 50)
        block_start = time_ns()
        for _ in 1:block
            differentiate!()
            state, parameters = Optimisers.update!(state, parameters, gradient)
            cursor += 1
        end
        push!(times, (time_ns()-block_start)/1e9)
        if cursor % 100 == 0 || cursor == updates
            prediction = vec(model_call(holdout, parameters))
            error = norm(prediction-truth) / norm(truth)
            row = (; updates=cursor, field_relative_l2=error, field_relative_by_component=[error],
                     coefficient_relative_error=Dict())
            push!(validation, row)
            if hit === nothing && error <= tolerance
                hit = merge(row, (; elapsed_s=elapsed()))
            end
        end
    end
    final = objective(parameters)
    differentiate!()  # Same final objective and gradient inspection as the Python runner.
    total = elapsed()
    isfinite(final) || error("nonfinite final objective")
    open(file -> write(file, initial_gradient), gradient_path, "w")
    return (; status="ok", dtype="float64", steps=updates, observed_updates=cursor, widths=[2,32,32,1],
            initial_loss=initial, final_loss=final,
            total_s=total, warm_s=sum(times[2:end]), first_block_s=first(times), setup_s=setup, block_times_s=times,
            validation, time_to_target=hit, host_peak_rss_bytes=Sys.maxrss(), device_peak_allocated_bytes=nothing)
end

println(JSON3.write(run_case(ARGS[1], ARGS[2], ARGS[3], parse(Int, ARGS[4]))))
