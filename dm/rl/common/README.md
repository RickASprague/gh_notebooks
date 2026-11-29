# common: code shared by the learners in dm/rl

Plain Julia files, `include`d by path (no package), so Revise-style REPL work in each project is unchanged.

| file | what | used by |
|:---|:---|:---|
| `envs.jl` | `EnvName`, `SPECS` (Gymnasium id, d, K, solved level, plot range), `get_env`, `outcome`, `success`, `envfile`, `parse_env` | ddqn, actor_critic, ppo |
| `plots.jl` | learning curves: `PlotStyle`, `learning_curve` (UnicodePlots), `learning_curve_figure` (CairoMakie), `show_curve` | ddqn, actor_critic, ppo |
| `pg.jl` | the policy-gradient core: actor/critic `Learner`, N envs, `rollout!`, GAE `advantages`, the loss's value and entropy terms, `step!` (Zygote + global-norm clip + Adam), `train!`, `evaluate`, checkpoints | actor_critic, ppo |

Each learner keeps its own hyperparameters per env (ddqn: `HYPER` in `src/envs.jl`; A2C and PPO:
`defaults`, `env_hyper` and `budget` in their algorithm file).

An algorithm on top of `pg.jl` defines, for its `Val(alg)`:

```julia
defaults(::Val{:alg})                       # NamedTuple of Learner hyperparameters
env_hyper(::Val{:alg}, e)                   # per-env overrides
budget(::Val{:alg}, e)                      # default training length, env steps
policy_objective(::Val{:alg}, l, logp_a, mb) → (L_π, stats)
update!(::Val{:alg}, l, batch) → stats      # gradient steps on one rollout's batch
```

## Environment

One for all of `dm/rl`, at its top:

```
dm/rl/
    Project.toml, Manifest.toml    Julia (Lux, Zygote, PyCall, CUDA, …); every project runs `julia --project`
    pyproject.toml, uv.lock        Python: gymnasium[box2d]
    .venv/                         PyCall's Python (global to the Julia depot)
    common/  ddqn/  actor_critic/  ppo/
```

`julia --project` (= `--project=@.`) searches up from the current directory, so running it inside any
project finds `dm/rl/Project.toml`. Setup (`uv sync`, `Pkg.build("PyCall")`) is in DDQN's README.

`EnvName` values are stored in checkpoints: add new envs **at the end** only.
