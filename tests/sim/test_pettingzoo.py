from pettingzoo.test import parallel_api_test

from homeswarm.sim.pz_env import HomeSwarmParallelEnv


def test_parallel_api():
    parallel_api_test(HomeSwarmParallelEnv("train", 1, days=1), num_cycles=200)
