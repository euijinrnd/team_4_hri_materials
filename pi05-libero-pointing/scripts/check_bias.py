"""Sanity check of the attention patch: with fixed noise, alpha=0 must be repeatable, and alpha=4 must change the
actions in a way that depends on where the target is. Run with the openpi environment on a GPU."""

import jax.numpy as jnp
import numpy as np
import tyro
from openpi.policies import policy_config
from openpi.training import config

from serve_point import Args, token_bias


def main(args: Args):
    policy = policy_config.create_trained_policy(config.get_config("pi05_libero"), args.ckpt_dir)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    noise = rng.standard_normal((10, 32)).astype(np.float32)

    def run(alpha, uv=(60.0, 130.0)):
        obs = {"observation/image": img.copy(), "observation/wrist_image": img.copy(),
               "observation/state": np.zeros(8, np.float32), "prompt": "pick up the bowl"}
        policy._sample_kwargs = {"img_token_bias": jnp.asarray(token_bias(uv, alpha, 1.5))[None]} if alpha else {}
        return policy.infer(obs, noise=noise)["actions"]

    a0, a0_again, a4, a4_far = run(0.0), run(0.0), run(4.0), run(4.0, (200.0, 30.0))
    print("alpha=0, repeated:            max diff", np.abs(a0 - a0_again).max())
    print("alpha=4 vs alpha=0:           max diff", np.abs(a4 - a0).max())
    print("alpha=4, target A vs target B: max diff", np.abs(a4 - a4_far).max())


if __name__ == "__main__":
    main(tyro.cli(Args))
