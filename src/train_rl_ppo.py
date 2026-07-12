# src/train_rl_ppo.py
import os, argparse
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
import gym
from carla_gym_env import CarlaSimpleDrivingEnv

def make_env(render=False):
    def _init():
        return CarlaSimpleDrivingEnv(render=render, max_steps=400)
    return _init

def main(total_timesteps=20000, render=False, tb_logdir='runs/ppo_carla', save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(tb_logdir, exist_ok=True)

    env = DummyVecEnv([make_env(render=render)])  # single env vectorized wrapper

    # configure tensorboard logging
    new_logger = configure(tb_logdir, ["tensorboard", "stdout"])
    model = PPO('MlpPolicy', env, verbose=1, tensorboard_log=tb_logdir)

    # attach logger
    model.set_logger(new_logger)

    # checkpoint callback
    checkpoint = CheckpointCallback(save_freq=2000, save_path=save_dir, name_prefix='ppo_carla')
    # (no separate evaluation env in this quick demo)

    model.learn(total_timesteps=total_timesteps, callback=checkpoint)
    model.save(os.path.join(save_dir, 'ppo_carla_final'))
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=20000, help='Total training timesteps (default 20k)')
    parser.add_argument('--render', action='store_true', help='Show vehicle camera during training (slower)')
    args = parser.parse_args()
    main(total_timesteps=args.timesteps, render=args.render)
