"""The policy network on one battle at a time, from the file bot/export.py writes."""

import json
import typing

import jax
import jax.numpy as jnp
import numpy as np

from pokejax.engine.observation import Observation
from pokejax.tables import load_tables
from pokejax.train.config import NetworkSection, _section
from pokejax.train.network import PokePolicy, initial_carry, reset_carry, vocabulary


def _template(cls, data, prefix):
	"""The example observation as nested NamedTuples, from its dotted leaves."""
	hints = typing.get_type_hints(cls)
	values = []
	for name in cls._fields:
		kind = hints.get(name)
		if isinstance(kind, type) and hasattr(kind, "_fields"):
			values.append(_template(kind, data, f"{prefix}{name}."))
		else:
			values.append(data[f"{prefix}{name}"])
	return cls(*values)


def _stack(value, template):
	"""One observation as JSON, as the template's leaves with a leading batch axis of 1."""
	if hasattr(template, "_fields"):
		return type(template)(*(_stack(value[n], getattr(template, n)) for n in template._fields))
	return np.asarray([value], dtype=template.dtype)


class Model:
	def __init__(self, path, greedy=True, seed=0):
		with np.load(path, allow_pickle=False) as data:
			config = _section(NetworkSection, "network", json.loads(str(data["network"])))
			self.template = _template(Observation, data, "obs.")
			self.model = PokePolicy(vocabulary(load_tables()), config)
			carry = initial_carry(config, (1,))
			shapes = self.model.init(jax.random.key(0), self.template, carry)["params"]
			flat, treedef = jax.tree_util.tree_flatten_with_path(shapes)
			values = []
			for key_path, leaf in flat:
				array = data[".params" + jax.tree_util.keystr(key_path)]
				if array.shape != leaf.shape or array.dtype != leaf.dtype:
					raise ValueError(f"parameter {jax.tree_util.keystr(key_path)} does not fit")
				values.append(jnp.asarray(array))
			self.params = jax.tree_util.tree_unflatten(treedef, values)
		self.carry = carry
		self.greedy = greedy
		self.key = jax.random.key(seed)
		self._step = jax.jit(self._forward)

	def _forward(self, params, carry, reset, obs, key):
		carry = reset_carry(carry, reset)
		after, logits, _ = self.model.apply({"params": params}, obs, carry)
		if self.greedy:
			action = jnp.argmax(logits, axis=-1)
		else:
			action = jax.random.categorical(key, logits)
		return after, action

	def act(self, observation: dict, reset: bool) -> int:
		"""The action (0-3 moves, 4-8 switches) for one decision; reset starts a new battle."""
		self.key, key = jax.random.split(self.key)
		obs = _stack(observation, self.template)
		self.carry, action = self._step(self.params, self.carry, jnp.array([reset]), obs, key)
		return int(action[0])

	def warm(self):
		"""Compile on the example observation, then forget it."""
		carry = self.carry
		self._step(self.params, carry, jnp.array([True]), self.template, self.key)[
			1
		].block_until_ready()
		self.carry = carry
