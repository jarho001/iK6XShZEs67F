"""Write a checkpoint's network as the bot's model file: the parameters, the network configuration
and one example observation (its leaves fix the input shapes and dtypes), without optimizer state.

Run from the repository root (it builds the engine once for the example):
  python bot/export.py CHECKPOINT [bot/model.npz]
"""

import json
import sys
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pokejax.env import Env
from pokejax.showdown.player import engine_observations, leaves
from pokejax.train.checkpoint import CONFIG_ENTRY


def main():
	source = Path(sys.argv[1])
	target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "model.npz"
	out = {}
	with np.load(source, allow_pickle=False) as data:
		config = json.loads(str(data[CONFIG_ENTRY]))
		out.update({name: data[name] for name in data.files if name.startswith(".params")})
	out["network"] = np.array(json.dumps(config["network"]))
	out["source"] = np.array(str(source))
	example = engine_observations(Env(), np.zeros((1, 2), np.int32), np.zeros(1, np.int32))
	for name, value in leaves(jax.device_get(example)).items():
		out["obs." + name] = np.asarray(value)
	np.savez_compressed(target, **out)
	params = sum(v.size for k, v in out.items() if k.startswith(".params"))
	print(f"{target}: {params:,} parameters, {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
	main()
