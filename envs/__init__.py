import gymnasium

gymnasium.register(
    id="SO101PickPlace-v0",
    entry_point="envs.so101_pickplace_env:SO101PickPlaceEnv",
    max_episode_steps=200,
)
