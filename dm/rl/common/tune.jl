# Optuna hyperparameter tuning for any learner in dm/rl (DDQN, A2C, PPO), one study per env.
# A project's experiments/tune.jl supplies two functions and calls tune_main:
#
#   suggest(trial, e) → NamedTuple    the search space: Learner keywords for env e
#   run(hp, e, seed, budget, report) → (; score, attrs, save)
#       trains with hp; calls report(avg100, progress) periodically and stops if it returns true
#       (pruned); score = mean greedy return (nothing if pruned); attrs = NamedTuple stored on the
#       trial; save(path) writes a checkpoint
#   tune_main(suggest, run; prefix, db, budget)       budget(e) = default training length for env e
#
# Command line (experiments/tune.jl):
#   work    <env> <worker> <trials> [budget]   one worker: ask → train → tell, `trials` times
#   confirm <env> <trial> <seed> [budget]      re-run a finished trial's params on a new seed
#   best    <env> [k=5]                        the top k trials, params as Learner keywords
#
# The study for env e is "<prefix>_<env>" in the SQLite file `db`; workers share it through that file
# and nothing else, so start one per core (experiments/run_optuna.sh). TPE proposes the params; the
# median pruner stops trials behind the median after a third of the budget.
#
# PyCall gotchas handled here: categorical choices must be Julia tuples (a Vector becomes a numpy
# array, which Optuna can't store); should_prune() returns a numpy bool_ once the pruner is active;
# TrialState is an IntEnum, which plain attribute access would turn into an Int.

const optuna = pyimport("optuna")
optuna.logging.set_verbosity(optuna.logging.WARNING)

trialstate(name) = pycall(pybuiltin("getattr"), PyObject, pyimport("optuna.trial").TrialState, name)
pybool(x) = pycall(pybuiltin("bool"), Bool, x)

function open_study(study, db; worker=0, startup=16, prune_after=0)
    mkpath(dirname(db))
    storage = optuna.storages.RDBStorage("sqlite:///$(abspath(db))";
                                         engine_kwargs=Dict("connect_args" => Dict("timeout" => 60)))
    return optuna.create_study(; study_name=study, storage, direction="maximize", load_if_exists=true,
        sampler=optuna.samplers.TPESampler(; seed=worker, multivariate=true, constant_liar=true,
                                           n_startup_trials=startup),
        pruner=optuna.pruners.MedianPruner(; n_startup_trials=12, n_warmup_steps=prune_after))
end

function work(s, suggest, run, e, worker, trials, budget, savedir)
    PRUNED, FAIL = trialstate("PRUNED"), trialstate("FAIL")
    for _ in 1:trials
        trial = s.ask()
        n = trial.number
        hp = suggest(trial, e)
        println("== worker $worker  trial $n  ", hp)
        flush(stdout)
        report(avg, progress) = begin
            isnan(avg) && return false
            trial.report(avg, progress)
            pybool(trial.should_prune())
        end
        try
            r = run(hp, e, n, budget, report)
            foreach(((k, v),) -> trial.set_user_attr(string(k), v), pairs(r.attrs))
            if r.score === nothing
                s.tell(trial; state=PRUNED)
                println("trial $n pruned  ", r.attrs)
            else
                r.save(joinpath(savedir, "trial_$n.jls"))
                s.tell(trial, r.score)
                println("trial $n: greedy $(round(r.score; digits=1))  ", r.attrs)
            end
        catch err
            println("trial $n failed: ", sprint(showerror, err, catch_backtrace()))
            s.tell(trial; state=FAIL)
        end
        flush(stdout)
    end
end

# FixedTrial answers suggest()'s calls with the stored values, so the same suggest rebuilds hp.
params_of(s, n, e, suggest) = suggest(optuna.trial.FixedTrial(s.trials[n+1].params), e)

function tune_main(suggest, run; prefix, db, budget)
    mode, e = ARGS[1], parse_env(ARGS[2])
    study = "$(prefix)_$(envfile(e))"
    arg(i, default) = length(ARGS) ≥ i ? parse(Int, ARGS[i]) : default
    if mode == "work"
        B = arg(5, budget(e))
        work(open_study(study, db; worker=arg(3, 0), prune_after=B ÷ 3), suggest, run, e, arg(3, 0),
             arg(4, 1), B, joinpath(dirname(db), envfile(e)))
    elseif mode == "confirm"
        s, n, seed = open_study(study, db), arg(3, 0), arg(4, 1)
        hp = params_of(s, n, e, suggest)
        println("== $study trial $n  seed $seed  ", hp)
        r = run(hp, e, seed, arg(5, budget(e)), (avg, p) -> false)
        println("confirm: trial $n seed $seed greedy $(round(r.score; digits=1))  ", r.attrs)
    elseif mode == "best"
        s = open_study(study, db)
        done = sort([t for t in s.trials if t.value !== nothing]; by=t -> -t.value)
        for t in done[1:min(arg(3, 5), end)]
            println("#$(t.number)  greedy $(round(t.value; digits=1))  ", params_of(s, t.number, e, suggest))
        end
    else
        error("mode must be work, confirm or best; got $mode")
    end
end

# ---- the run() for pg.jl learners (A2C, PPO); needs pg.jl and the algorithm file included ----

function pg_run(alg)
    return function (hp, e, seed, steps, report)
        l = Learner(alg, e; seed, hp...)
        pruned = false
        train!(l; steps, seed, every=max(1, steps ÷ 12), plots=NoPlot,
               report=(l, avg) -> (pruned = report(avg, l.steps)))
        attrs = (; avg100=avg_last(l.returns), steps=l.steps)
        score = pruned ? nothing : mean(evaluate(l; episodes=20))
        return (; score, attrs, save=path -> save_learner(path, l))
    end
end
