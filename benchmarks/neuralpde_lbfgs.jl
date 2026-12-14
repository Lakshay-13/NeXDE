# NeuralPDE.jl matched PDE fixture using the native Optim.jl L-BFGS optimizer.
const CLOCK_ID = parse(Cint, ARGS[7])

function clock_ns()
    value = Ref{NTuple{2, Clong}}()
    result = ccall(:clock_gettime, Cint, (Cint, Ref{NTuple{2, Clong}}), CLOCK_ID, value)
    result == 0 || error("clock_gettime failed")
    seconds, nanos = value[]
    return UInt64(seconds) * 1_000_000_000 + UInt64(nanos)
end

const LAUNCH = clock_ns()

using ADTypes: AutoEnzyme
using DomainSets: Interval
using Enzyme
using JSON3
using LinearAlgebra
using Lux: Chain, Dense
using ModelingToolkit
using NeuralPDE
using Optim
using Random: Xoshiro
using SymbolicIndexingInterface: getp

base_tanh(x) = tanh(x)
elapsed() = (clock_ns() - LAUNCH) / 1e9

function run_case(name, request_path, gradient_path, config, case_target, stride, history_size)
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Julia must use one thread")
    pkgversion(NeuralPDE) == v"7.5.0" || error("requires NeuralPDE 7.5.0")
    pkgversion(Optim) == v"2.3.2" || error("requires Optim 2.3.2")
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
    function value_gradient!(p, g)
        fill!(g, 0.)
        _, loss = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(objective),
            Enzyme.Active, Enzyme.Duplicated(p, g))
        return loss
    end

    initial = value_gradient!(parameters, gradient)
    isfinite(initial) && all(isfinite, gradient) || error("nonfinite initial objective")
    initial_gradient = copy(gradient)
    checks = NamedTuple[]
    blocks = Float64[]
    last_check = UInt64(0)
    accepted, callbacks = 0, -1
    joint, values, gradients = 0, 0, 0
    previous = copy(parameters)
    reference_norm = norm(truth)

    function audit!(attempts, p)
        started = clock_ns()
        evals = joint + values + gradients
        if !isempty(checks)
            previous_check = last(checks)
            if previous_check.iterations == attempts && previous_check.optimizer_evaluations == evals
                return nothing
            end
            push!(blocks, (started - last_check) / 1e9)
        end
        field_error = norm(vec(model_call(holdout, p)) - truth) / reference_norm
        loss = value_gradient!(p, gradient)
        isfinite(field_error) && isfinite(loss) || error("nonfinite independent validation")
        push!(checks, (; iterations=attempts, accepted_iterations=accepted, optimizer_evaluations=evals,
            joint_calls=joint, value_only_calls=values, gradient_only_calls=gradients,
            field_relative_l2=field_error, common_loss=loss,
            target_met=field_error <= case_target.field_l2 && loss <= case_target.loss, elapsed_s=elapsed()))
        last_check = clock_ns()
        return nothing
    end

    function objective_and_gradient!(F, G, p)
        if G === nothing
            values += 1
            return objective(p)
        elseif F === nothing
            gradients += 1
            fill!(G, 0.)
            Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(objective),
                Enzyme.Active, Enzyme.Duplicated(p, G))
            return nothing
        end
        joint += 1
        return value_gradient!(p, G)
    end

    function checkpoint(state)
        callbacks += 1
        callbacks == 0 && return false
        if state.x != previous
            accepted += 1
            copyto!(previous, state.x)
        end
        if callbacks % stride == 0
            audit!(callbacks, state.x)
        end
        return false
    end

    audit!(0, parameters)
    setup = elapsed()
    objective_pair = Optim.NLSolversBase.only_fg!(objective_and_gradient!)
    options = Optim.Options(;
        iterations=config.iterations, g_abstol=config.g_abstol, f_reltol=config.f_reltol,
        f_calls_limit=config.f_calls_limit, g_calls_limit=config.g_calls_limit,
        allow_f_increases=config.allow_f_increases, callback=checkpoint)
    result = Optim.optimize(objective_pair, parameters, Optim.LBFGS(m=history_size), options)
    attempts = Optim.iterations(result)
    accepted <= callbacks <= attempts || error("optimizer iteration counters disagree")
    audit!(attempts, Optim.minimizer(result))
    final = last(checks)
    target_index = findfirst(check -> check.target_met, checks)
    hit = isnothing(target_index) ? nothing : checks[target_index]
    total = elapsed()
    open(file -> write(file, initial_gradient), gradient_path, "w")
    return (; status="ok", optimizer="optim-hager-zhang-lbfgs", initial_loss=initial,
        final_loss=final.common_loss, final_l2=final.field_relative_l2,
        attempted_iterations=attempts, accepted_iterations=accepted,
        optimizer_evaluations=joint + values + gradients, joint_calls=joint, value_only_calls=values,
        gradient_only_calls=gradients, reported_f_calls=Optim.f_calls(result), reported_g_calls=Optim.g_calls(result),
        audit_value_gradient_calls=1 + length(checks), elapsed_to_final_s=total, setup_s=setup,
        first_block_s=isempty(blocks) ? nothing : first(blocks),
        warm_s=length(blocks) > 1 ? sum(blocks[2:end]) : nothing, training_blocks_s=blocks,
        validation=checks, time_to_target=hit, converged=Optim.converged(result), launch_clock_ns=LAUNCH,
        stop_reason=Optim.iteration_limit_reached(result) ? "iteration limit" : string(result.stopped_by),
        host_peak_rss_bytes=Sys.maxrss())
end

plan = JSON3.read(read(ARGS[4], String))
base = JSON3.read(read(ARGS[5], String))
config = merge(NamedTuple(plan.optimizer_options), (; iterations=parse(Int, ARGS[6])))
println(JSON3.write(run_case(ARGS[1], ARGS[2], ARGS[3], config,
    base.cases[Symbol(ARGS[1])], base.validation_every, base.history_size)))
