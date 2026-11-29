# Train one configuration on many seeds at once, one single-threaded process per seed, and keep the best.
#
# Why seeds, not threads: one RL run is a sequential chain (env step → action → update), each link a
# few μs, so it can't use more than one core. Parallel env processes don't help either: a LunarLander
# step costs ~25 μs and moving it between processes about the same (sync 41k vs async 40k env-steps/s
# at 16 envs). Seeds are independent, so 48 of them fill a 48-thread machine in about the wall time of
# one run, and the spread across seeds says how much one result can be trusted.
#
# Used by each project's train.jl:
#
#   opts = parse_train_args(ARGS)       # env [budget] [--seeds N] [--seed s --out path]
#   opts.child  → train one seed, save to opts.out, print "SCORE <greedy mean>" last
#   otherwise   → train_seeds(...) runs the children, then the parent keeps the best
#
# Needs Statistics and Printf.

Base.@kwdef struct TrainArgs
    env::String
    budget::Union{Int, Nothing} = nothing
    seeds::Int = Sys.CPU_THREADS            # all hardware threads by default
    seed::Int = 0
    out::Union{String, Nothing} = nothing   # set → this process is one child seed
end

ischild(o::TrainArgs) = o.out !== nothing

function parse_train_args(args)
    pos, kw = String[], Dict{String, String}()
    i = 1
    while i ≤ length(args)
        if startswith(args[i], "--")
            kw[args[i][3:end]] = args[i+1]
            i += 2
        else
            push!(pos, args[i])
            i += 1
        end
    end
    isempty(pos) && error("usage: train.jl <env> [budget] [--seeds N]")
    return TrainArgs(; env=pos[1], budget=length(pos) ≥ 2 ? parse(Int, pos[2]) : nothing,
                       seeds=parse(Int, get(kw, "seeds", string(Sys.CPU_THREADS))),
                       seed=parse(Int, get(kw, "seed", "0")), out=get(kw, "out", nothing))
end

# Run `script` once per seed 1…N as `julia -t 1 script env [budget] --seed s --out dir/seed_s.jls`,
# each logging to dir/seed_s.log; wait for all; return (seed, score) for every child that finished.
function train_seeds(script, o::TrainArgs, dir)
    mkpath(dir)
    jl = Base.julia_cmd()
    budget = o.budget === nothing ? String[] : [string(o.budget)]
    println("training $(o.seeds) seeds in parallel → $dir/seed_<s>.{jls,log}")
    t0 = time()
    @sync for s in 1:o.seeds
        cmd = `$jl -t 1 $script $(o.env) $budget --seed $s --out $(joinpath(dir, "seed_$s.jls"))`
        log = joinpath(dir, "seed_$s.log")
        @async run(pipeline(ignorestatus(cmd); stdout=log, stderr=log))
    end
    results = NamedTuple[]
    for s in 1:o.seeds
        lines = readlines(joinpath(dir, "seed_$s.log"))
        sc = filter(startswith("SCORE "), lines)
        mt = filter(startswith("METRICS "), lines)
        if isempty(sc)
            println("seed $s: no score (see seed_$s.log)")
            continue
        end
        m = isempty(mt) ? (; solved_at=-1, peak=NaN, peak_at=-1) :
            (v = split(last(mt)); (; solved_at=parse(Int, v[2]), peak=parse(Float64, v[3]), peak_at=parse(Int, v[4])))
        push!(results, (; seed=s, score=parse(Float64, split(last(sc))[2]), m...))
    end
    scores = [r.score for r in results]
    @printf("%d/%d seeds finished in %.0f s.  greedy: mean %.1f ± %.1f, median %.1f, min %.1f, max %.1f\n",
            length(results), o.seeds, time() - t0, mean(scores), std(scores), median(scores),
            minimum(scores), maximum(scores))
    return sort(results; by=r -> -r.score)
end

# Sample efficiency of one learning curve. returns[i] ended at env step (or episode) steps[i];
# avg = the trailing 100-episode mean, counted only once 100 episodes exist.
#   solved_at   steps when avg first reached `solved` (-1 if never)
#   peak        the highest avg, and peak_at the steps when it was reached
function curve_metrics(returns, steps, solved; w=100)
    n = length(returns)
    n < w && return (; solved_at=-1, peak=NaN, peak_at=-1)
    c = cumsum(vcat(0.0, returns))
    avg = [(c[i+1] - c[i-w+1]) / w for i in w:n]          # avg[j] covers episodes j … j+w−1
    j = findfirst(≥(solved), avg)
    k = argmax(avg)
    return (; solved_at=j === nothing ? -1 : steps[j+w-1], peak=avg[k], peak_at=steps[k+w-1])
end

# The line a child prints for the parent (after SCORE).
print_metrics(returns, steps, solved) =
    (m = curve_metrics(returns, steps, solved); println("METRICS $(m.solved_at) $(m.peak) $(m.peak_at)"))

# Copy the best seed's checkpoint to `path`; print and save the ranking and the sample-efficiency
# summary. `solved` = the env's solved level; `unit` = what steps count ("env steps", "episodes").
function keep_best(results, dir, path, solved; unit="env steps")
    ok = [r for r in results if r.solved_at ≥ 0]
    open(joinpath(dir, "summary.txt"), "w") do io
        println(io, "seed  greedy  solved_at  peak_avg100  peak_at   ($unit)")
        for r in results
            @printf(io, "%4d  %6.1f  %9s  %11.1f  %7d\n", r.seed, r.score,
                    r.solved_at < 0 ? "never" : string(r.solved_at), r.peak, r.peak_at)
        end
    end
    println("seeds ≥ $solved: $(count(r -> r.score ≥ solved, results))/$(length(results));  top 5: ",
            join(("seed $(r.seed) $(round(r.score; digits=1))" for r in first(results, 5)), ",  "))
    if !isempty(ok)
        sa = [r.solved_at for r in ok]
        @printf("%s to solve (avg100 ≥ %d): median %d, min %d, max %d  (%d/%d seeds solved in training)\n",
                unit, solved, round(Int, median(sa)), minimum(sa), maximum(sa), length(ok), length(results))
    else
        println("no seed's training avg100 reached $solved")
    end
    pk = [r.peak_at for r in results if r.peak_at ≥ 0]
    isempty(pk) || @printf("peak avg100: median %.1f, reached at median %d %s\n",
                           median([r.peak for r in results if r.peak_at ≥ 0]), round(Int, median(pk)), unit)
    best = first(results)
    cp(joinpath(dir, "seed_$(best.seed).jls"), path; force=true)
    println("best: seed $(best.seed) → $path  (greedy $(round(best.score; digits=1)), solved at ",
            best.solved_at < 0 ? "never" : "$(best.solved_at) $unit", ")")
    println("per-seed table → ", joinpath(dir, "summary.txt"))
    return best.seed
end
