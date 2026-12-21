"""pi05_libero policy server with optional "pointing -> attention weight" steering.

Extra (optional) request keys, popped before the normal openpi transforms:
  point_uv    : (x, y) pixel coords of the pointed target in the 224x224 base-camera image fed to the model
  point_alpha : additive attention-logit bias at the target patch (0 / absent = no steering)
  point_sigma : Gaussian width in patches (default 1.5; SigLIP grid is 16x16 patches of 14 px)
  point_crop  : 224x224x3 image placed in the normally masked-out right_wrist camera slot
"""

import dataclasses
import logging
import socket

import jax.numpy as jnp
import numpy as np
import tyro

from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config

GRID = 16
PATCH = 224 / GRID


def token_bias(uv, alpha, sigma):
    cx, cy = (np.arange(GRID) + 0.5) * PATCH, (np.arange(GRID) + 0.5) * PATCH
    xx, yy = np.meshgrid(cx, cy)  # row-major (h, w) like SigLIP's token order
    d2 = ((xx - uv[0]) ** 2 + (yy - uv[1]) ** 2) / PATCH**2
    return (alpha * np.exp(-d2 / (2 * sigma**2))).reshape(-1).astype(np.float32)


class PointPolicy:
    def __init__(self, policy):
        self._p = policy

    @property
    def metadata(self):
        return self._p.metadata

    def infer(self, obs):
        crop = obs.pop("point_crop", None)
        if crop is not None:
            # put a zoomed crop around the pointed target into the (normally masked-out) right_wrist slot
            orig = self._p._input_transform

            def with_crop(x, orig=orig, crop=crop):
                x = orig(x)
                x["image"]["right_wrist_0_rgb"] = np.asarray(crop)
                x["image_mask"]["right_wrist_0_rgb"] = np.True_
                return x

            self._p._input_transform = with_crop
            try:
                return self._infer_bias(obs)
            finally:
                self._p._input_transform = orig
        return self._infer_bias(obs)

    def _infer_bias(self, obs):
        uv = obs.pop("point_uv", None)
        alpha = float(obs.pop("point_alpha", 0.0))
        sigma = float(obs.pop("point_sigma", 1.5))
        if uv is not None and alpha != 0.0:
            self._p._sample_kwargs = {"img_token_bias": jnp.asarray(token_bias(np.asarray(uv), alpha, sigma))[None]}
        else:
            self._p._sample_kwargs = {}
        try:
            return self._p.infer(obs)
        finally:
            self._p._sample_kwargs = {}


@dataclasses.dataclass
class Args:
    ckpt_dir: str = "gs://openpi-assets/checkpoints/pi05_libero"
    host: str = "127.0.0.1"
    port: int = 8000


def main(args: Args):
    policy = _policy_config.create_trained_policy(_config.get_config("pi05_libero"), args.ckpt_dir)
    logging.info("serving on %s:%d", socket.gethostname(), args.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=PointPolicy(policy), host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
