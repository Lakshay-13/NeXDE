# Native NeuralPDE posterior sampler for a matched inverse ODE.
using AdvancedHMC, Distributions, JSON3, LogDensityProblems, Lux, MCMCChains, NeuralPDE
using Random, SciMLBase, Statistics

function record(spec, seed; autodiff=false)
    start = time_ns()
    Random.seed!(seed)
    network = Lux.Chain(Lux.Dense(1, 1))
    weight, bias = Float64.(Tuple(spec.initial_parameters))
    initial = (layer_1=(weight=reshape([weight], 1, 1), bias=[bias]),)
    initial_field = Float64(spec.initial_field)
    spacing = Float64(spec.physics_spacing)
    tspan = (Float64(spec.t0), Float64(spec.t1))
    prior = Distributions.Normal(Float64.(Tuple(spec.coefficient_prior))...)
    problem = SciMLBase.ODEProblem((u, coefficient, t) -> coefficient, initial_field,
                                     tspan, Float64(spec.coefficient_prior[1]))
    draws = Int(spec.transitions)
    kernel = NeuralPDE.BNNODE(network, AdvancedHMC.HMC;
        draw_samples=draws, numensemble=draws-div(draws, 10)-1,
        dataset=[Float64.(spec.observations), Float64.(spec.times)], param=[prior],
        l2std=[Float64(spec.observation_sigma)], phystd=[Float64(spec.physics_sigma)],
        priorsNNw=Float64.(Tuple(spec.network_prior)), init_params=initial, physdt=spacing,
        autodiff=autodiff, progress=false, verbose=false, nchains=1,
        MCMCkwargs=(n_leapfrog=Int(spec.leapfrog_steps),),
        Adaptorkwargs=(Adaptor=AdvancedHMC.StanHMCAdaptor, Metric=AdvancedHMC.UnitEuclideanMetric,
                      targetacceptancerate=Float64(spec.target_acceptance)))
    result = SciMLBase.solve(problem, kernel; saveat=0.17)
    sample = result.original
    statistics = sample.statistics
    keep = map(stat -> !stat.is_adapt, statistics)
    length(statistics) == draws || error("unexpected AdvancedHMC transition count")
    coordinates = Float64.(spec.query)
    a, b, coefficient = eachrow(reduce(hcat, sample.samples[keep]))
    fields = [initial_field + (t - tspan[1]) * (a[i] * t + b[i]) for i in eachindex(a), t in coordinates]
    solve_seconds = (time_ns()-start)/1e9
    return (solve_s=solve_seconds, retained=count(keep), warmup=count(!, keep), seed=seed,
            coefficient=collect(coefficient), fields=[collect(column) for column in eachcol(fields)],
            acceptance=mean(stat.acceptance_rate for stat in statistics[keep]),
            nonfinite=count(stat -> stat.numerical_error, statistics[keep]),
            autodiff=autodiff, julia=string(VERSION), neuralpde=string(pkgversion(NeuralPDE)),
            advancedhmc=string(pkgversion(AdvancedHMC)))
end

function main(args)
    autodiff = "--autodiff" in args
    args = filter(arg -> arg != "--autodiff", args)
    spec = JSON3.read(read(args[1], String))
    result = record(spec, parse(Int, args[2]); autodiff)
    if length(args) >= 3
        warm = record(spec, parse(Int, args[3]); autodiff)
        result = (first=result, warm=warm)
    end
    println(JSON3.write(result))
end

main(ARGS)
