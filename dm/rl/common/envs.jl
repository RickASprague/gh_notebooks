# Which Gymnasium problem, shared by every learner in dm/rl (ddqn, actor_critic, ppo). Only facts
# about the env live here: id, state size d, action count K, the "solved" level, how an episode
# ended. Each learner keeps its own hyperparameter overrides per env.
#
#   LUNAR_LANDER  LunarLander-v3  d = 8, K = 4   r ∈ ~[−100, 100] per step, solved at 200
#   CARTPOLE      CartPole-v1     d = 4, K = 2   r = +1 per step, capped at 500, solved at 475
#   ACROBOT       Acrobot-v1      d = 6, K = 3   r = −1 per step until the tip clears the bar, capped at 500, solved at −100
#   MOUNTAIN_CAR  MountainCar-v0  d = 2, K = 3   r = −1 per step until x ≥ 0.5, capped at 200, solved at −110
#
# LunarLander obs: x, y, vx, vy, angle, angular velocity, left-leg contact, right-leg contact;
#   actions: 0 noop, 1 left engine, 2 main engine, 3 right engine.
# CartPole obs: cart x, cart v, pole angle, pole angular velocity; actions: push left / right.
# Acrobot obs: cos θ₁, sin θ₁, cos θ₂, sin θ₂, θ̇₁, θ̇₂; actions: torque −1 / 0 / +1 on the elbow.
# MountainCar obs: x ∈ [−1.2, 0.6], v ∈ [−0.07, 0.07]; actions: push left / none / right.
#   Sparse: a random policy almost never reaches the flag, so every episode is −200 until one does.
#   Note v is ~15× smaller than x and nothing normalizes it.
#
# New members go at the END: checkpoints store envname, and appending keeps existing values.
#
# Needs: PyCall (Python is dm/rl/.venv, set up as in ddqn's README).

@enum EnvName LUNAR_LANDER CARTPOLE ACROBOT MOUNTAIN_CAR

#   id       Gymnasium id
#   obs, actions   d, K
#   solved   "solved" level of the 100-episode average (dashed line on the plot)
#   ylim     plot's minimum y-range, widened to the data
const SPECS = Dict(
    LUNAR_LANDER => (; id="LunarLander-v3", obs=8, actions=4, solved=200, ylim=(-400, 320)),
    CARTPOLE     => (; id="CartPole-v1", obs=4, actions=2, solved=475, ylim=(0, 520)),
    ACROBOT      => (; id="Acrobot-v1", obs=6, actions=3, solved=-100, ylim=(-520, 0)),
    MOUNTAIN_CAR => (; id="MountainCar-v0", obs=2, actions=3, solved=-110, ylim=(-210, 0)),
)

spec(e::EnvName) = SPECS[e]

# File stem: LUNAR_LANDER → "lunar_lander"; and back, for command-line arguments.
envfile(e::EnvName) = lowercase(string(e))
parse_env(s) = only(e for e in instances(EnvName) if envfile(e) == lowercase(s))

function get_env(e::EnvName; render=false)
    gym = pyimport("gymnasium")
    env = gym.make(spec(e).id; render_mode=(render ? "human" : nothing))
    # action_space.n is a numpy int64, which PyCall leaves as a PyObject; .item() → Python int → Int
    dims = (Int(env.observation_space.shape[1]), Int(env.action_space.n.item()))
    dims == (spec(e).obs, spec(e).actions) ||
        error("$(spec(e).id): gym says (d, K) = $dims, SPECS says $((spec(e).obs, spec(e).actions))")
    return env
end

# How an episode ended. LunarLander: the terminal reward replaces the step reward (+100 came to
# rest, −100 body hit / out of bounds). CartPole: terminated = pole fell or cart left the track;
# truncated = survived the 500-step cap, which is the goal. Acrobot / MountainCar: terminated =
# reached the goal (the only way out early); truncated = ran out the clock.
function outcome(e::EnvName, r, terminated, truncated)
    e == CARTPOLE && return truncated ? :balanced : :fell
    e == ACROBOT && return terminated ? :swung_up : :timeout
    e == MOUNTAIN_CAR && return terminated ? :summit : :timeout
    return truncated ? :timeout : (r == 100 ? :landed : :crashed)
end

success(o::Symbol) = o ∈ (:landed, :balanced, :swung_up, :summit)
