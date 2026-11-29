"""Ladder play on Pokemon Showdown, [Gen 5] Random Battle: the policy network on the CPU, a random
delay before every choice, a random pause between battles, one battle at a time.

  PS_USERNAME=... PS_PASSWORD=... python bot/play.py --games 1
  python bot/play.py --server ws://127.0.0.1:8000/showdown/websocket --name Bot --games 1   (no password)

Stop after the current battle: create the file STOP in the log directory.
Logs (--logs, default ./logs): games.jsonl (one row per battle), pms.jsonl, battles/<room>.log.
"""

import argparse
import asyncio
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import websockets

from bot.model import Model

LIVE = "wss://sim3.psim.us/showdown/websocket"
LOGIN = "https://play.pokemonshowdown.com/api/login"
FORMAT = "gen5randombattle"
VIEW = Path(__file__).resolve().parent / "view.cjs"
GRACE = 1800  # seconds a battle may run past --hours before the bot forfeits


def toid(name):
	return "".join(c for c in name.lower() if c.isalnum())


def log(*args):
	print(time.strftime("%Y-%m-%d %H:%M:%S"), *args, flush=True)


def post_login(name, password, challstr):
	body = urllib.parse.urlencode({"name": name, "pass": password, "challstr": challstr}).encode()
	request = urllib.request.Request(LOGIN, data=body, headers={"User-Agent": "showdown-bot"})
	with urllib.request.urlopen(request, timeout=30) as response:
		return json.loads(response.read().decode()[1:])


async def login(ws, name, password):
	while True:
		msg = await ws.recv()
		if "|challstr|" in msg:
			challstr = msg.split("|challstr|", 1)[1].strip()
			break
	if password is None:
		await ws.send(f"|/trn {name},0,")
	else:
		data = await asyncio.to_thread(post_login, name, password, challstr)
		if not data.get("actionsuccess") or not data.get("assertion"):
			raise SystemExit("login failed: " + json.dumps(data.get("error") or data)[:300])
		await ws.send(f"|/trn {name},0,{data['assertion']}")
	while True:
		msg = await asyncio.wait_for(ws.recv(), 30)
		for line in msg.splitlines():
			parts = line.split("|")
			if line.startswith("|updateuser|") and toid(parts[2]) == toid(name) and parts[3] == "1":
				return
		if "|nametaken|" in msg:
			raise SystemExit("name rejected: " + msg.strip())


class Bot:
	def __init__(self, args):
		self.args = args
		self.logs = args.logs
		(self.logs / "battles").mkdir(parents=True, exist_ok=True)
		self.model = Model(args.model, greedy=not args.sampled)
		self.model.warm()

	def record_pm(self, msg):
		"""Private messages from other users (not challenges or server notices)."""
		parts = msg.split("|", 4)
		if len(parts) < 5 or parts[4].startswith("/"):
			return
		with (self.logs / "pms.jsonl").open("a", encoding="utf-8") as f:
			row = {"time": time.time(), "from": parts[2].strip(), "text": parts[4].strip()}
			f.write(json.dumps(row) + "\n")
		log("pm from", parts[2].strip())

	async def other(self, ws, msg):
		"""Messages outside a battle: challenges are rejected, PMs recorded."""
		if msg.startswith("|pm|") and "|/challenge" in msg:
			await ws.send(f"|/reject {toid(msg.split('|')[2])}")
		elif msg.startswith("|pm|"):
			self.record_pm(msg)
		elif msg.startswith("|popup|"):
			log("server:", msg.strip()[:200])

	async def play(self, ws, room, first, me, hard_deadline):
		"""One battle; returns its journal row."""
		node = await asyncio.create_subprocess_exec(
			"node", str(VIEW), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
		)

		async def nodecall(value):
			node.stdin.write((json.dumps(value) + "\n").encode())
			await node.stdin.drain()
			result = json.loads(await node.stdout.readline())
			if result.get("type") == "fatal":
				raise RuntimeError(result["error"].splitlines()[0])
			return result

		transcript = (self.logs / "battles" / f"{room}.log").open("a", encoding="utf-8")
		row = {"room": room, "me": me, "start": time.time(), "decisions": 0, "fallbacks": 0}
		row["errors"] = []
		view_ok = True
		forfeited = False
		# An abandoned battle without the timer never ends; with it, an absent player loses on time.
		await ws.send(f"{room}|/timer on")

		async def receive():
			nonlocal forfeited
			while True:
				try:
					return await asyncio.wait_for(ws.recv(), 60)
				except TimeoutError:
					if time.time() > hard_deadline and not forfeited:
						log("hard deadline passed during the battle: forfeiting")
						row["errors"].append("forfeited at the hard deadline")
						await ws.send(f"{room}|/forfeit")
						forfeited = True

		def scan(lines):
			for line in lines:
				parts = line.split("|")
				if line.startswith("|player|") and len(parts) > 3 and parts[3]:
					row.setdefault("players", {})[parts[2]] = parts[3]
				elif line.startswith("|turn|"):
					row["turns"] = int(parts[2])
				elif line.startswith("|raw|") and "rating" in line:
					row.setdefault("rating", []).append(line[5:])
				elif line.startswith("|error|"):
					row["errors"].append(line)
				elif line.startswith(("|c|", "|c:|")):
					user, text = (
						(parts[3], parts[4:]) if parts[1] == "c:" else (parts[2], parts[3:])
					)
					if toid(user) != toid(me):
						row.setdefault("chat", []).append(user.strip() + ": " + "|".join(text))

		msg = first
		try:
			while True:
				if not msg.startswith(">" + room):
					await self.other(ws, msg)
					msg = await receive()
					continue
				transcript.write(msg + "\n")
				lines = msg.splitlines()
				scan(lines)
				end = next((x for x in lines if x.startswith(("|win|", "|tie|"))), None)
				if end:
					row["winner"] = end.split("|")[2] if end.startswith("|win|") else None
					try:  # rating lines arrive just after the result
						while True:
							extra = await asyncio.wait_for(ws.recv(), 5)
							if extra.startswith(">" + room):
								transcript.write(extra + "\n")
								scan(extra.splitlines())
					except TimeoutError:
						pass
					await ws.send("|/leave " + room)
					return row
				request_line = next(
					(x for x in lines if x.startswith("|request|") and len(x) > 10), None
				)
				request = json.loads(request_line[9:]) if request_line else {}
				result = {"type": "none"}
				if view_ok:
					try:
						result = await nodecall({"type": "receive", "text": msg})
					except Exception as error:  # noqa: BLE001 - the server's default from here
						view_ok = False
						row["errors"].append("view: " + str(error))
						log("view failed, default choices from here:", error)
				if (
					result["type"] == "decision" or (not view_ok and request_line)
				) and not request.get("wait"):
					tick = time.monotonic()
					choice = None
					if result["type"] == "decision":
						try:
							action = await asyncio.to_thread(
								self.model.act, result["observation"], result["reset"]
							)
							choice = (await nodecall({"type": "action", "action": action}))[
								"choice"
							]
						except Exception as error:  # noqa: BLE001
							view_ok = False
							row["errors"].append("act: " + str(error))
							log("choice failed, default choices from here:", error)
					if choice is None:
						choice = "default"
						row["fallbacks"] += 1
					wait = random.uniform(*self.args.delay) - (time.monotonic() - tick)
					if wait > 0:
						await asyncio.sleep(wait)
					rqid = request.get("rqid")
					await ws.send(f"{room}|/choose {choice}" + (f"|{rqid}" if rqid else ""))
					row["decisions"] += 1
				msg = await receive()
		finally:
			transcript.close()
			if node.returncode is None:
				node.terminate()
				await node.wait()

	async def run(self, password):
		args = self.args
		stop = self.logs / "STOP"
		stop.unlink(missing_ok=True)
		journal = (self.logs / "games.jsonl").open("a", encoding="utf-8")
		played = 0
		seen = set()
		deadline = time.time() + args.hours * 3600 if args.hours else float("inf")

		def more():
			return played < args.games and not stop.exists() and time.time() < deadline

		while more():
			try:
				async with websockets.connect(args.server, max_size=None) as ws:
					await login(ws, args.name, password)
					log("logged in as", args.name)
					while more():
						await ws.send(f"|/search {FORMAT}")
						log(f"searching ({played + 1}/{args.games})")
						while True:
							msg = await ws.recv()
							if msg.startswith(">battle-" + FORMAT):
								room = msg.split("\n", 1)[0][1:]
								if room not in seen:
									break
							else:
								await self.other(ws, msg)
						seen.add(room)
						log("battle", room)
						row = await self.play(ws, room, msg, args.name, deadline + GRACE)
						winner = row.get("winner")
						row.update(
							end=time.time(),
							model=str(args.model),
							greedy=not args.sampled,
							won=winner is not None and toid(winner) == toid(args.name),
						)
						journal.write(json.dumps(row) + "\n")
						journal.flush()
						played += 1
						outcome = "win" if row["won"] else ("tie" if winner is None else "loss")
						log("result:", outcome, "turns", row.get("turns"), *row.get("rating", []))
						if more():
							pause = random.uniform(*args.pause)
							log(f"pause {pause:.0f} s")
							await asyncio.sleep(pause)
			except (websockets.ConnectionClosed, OSError, TimeoutError) as error:
				log("connection lost:", repr(error), "- reconnecting in 60 s")
				await asyncio.sleep(60)
		log("done:", played, "battles")


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--games", type=int, default=1)
	parser.add_argument("--hours", type=float, default=None, help="no new search after this long")
	parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parent / "model.npz")
	parser.add_argument("--sampled", action="store_true", help="sample actions (default greedy)")
	parser.add_argument("--delay", type=float, nargs=2, default=(5.0, 10.0))
	parser.add_argument("--pause", type=float, nargs=2, default=(60.0, 300.0))
	parser.add_argument(
		"--server", default=LIVE, help="a websocket URL; not the live server: no password"
	)
	parser.add_argument("--name", default=os.environ.get("PS_USERNAME"))
	parser.add_argument("--logs", type=Path, default=Path("logs"))
	args = parser.parse_args()
	if not args.name:
		raise SystemExit("set PS_USERNAME (and PS_PASSWORD), or --name")
	password = os.environ.get("PS_PASSWORD") if args.server == LIVE else None
	if args.server == LIVE and not password:
		raise SystemExit("set PS_PASSWORD")
	bot = Bot(args)
	log("model ready:", args.model, "sampled" if args.sampled else "greedy")
	asyncio.run(bot.run(password))


if __name__ == "__main__":
	main()
