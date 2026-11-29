'use strict';
/* The bot's view of one battle: Showdown protocol in, the network's observation and the Showdown
 * choice of its action out (JSON lines on stdin/stdout). Uses only reference/player-view.cjs and
 * data/gen5-data-v1.json; the request helpers are copies of reference/showdown-player.cjs's, which
 * needs the vendored simulator.
 *   in:  {"type": "receive", "text": MSG}  -> {"type": "none"} | {"type": "decision", "observation", "reset"}
 *   in:  {"type": "action", "action": A}   -> {"choice": "move 1" | "switch 3" ...}
 */
const readline = require('node:readline');
const path = require('node:path');
const {PlayerView} = require(path.join(__dirname, '..', 'reference', 'player-view.cjs'));

function identName(ident) {
	return ident.slice(ident.indexOf(': ') + 2);
}

function teamOrder(view, request) {
	const members = view.sides[view.me].members;
	const active = request.side.pokemon.length ? identName(request.side.pokemon[0].ident) : null;
	const activeSlot = members.findIndex(member => member.name === active);
	const bench = members.map((member, slot) => slot).filter(slot => slot !== activeSlot);
	return {members, activeSlot, bench};
}

function learnerChoice(view, request, action) {
	if (action < 4) return 'move ' + (action + 1);
	const {members, bench} = teamOrder(view, request);
	const slot = bench[action - 4];
	if (slot === undefined) throw new Error('No switch target for action ' + action);
	const name = members[slot].name;
	const position = request.side.pokemon.findIndex(entry => identName(entry.ident) === name);
	if (position < 0) throw new Error('No request entry for ' + name);
	return 'switch ' + (position + 1);
}

function requestMask(view, request, kind) {
	const mask = Array(9).fill(false);
	if (kind === 'none') {
		mask[0] = true;
		return mask;
	}
	if (kind === 'move') {
		request.active[0].moves.forEach((move, slot) => {
			mask[slot] = !move.disabled && (move.pp === undefined || move.pp > 0);
		});
	}
	const canSwitch = kind === 'switch' || request.active[0].trapped !== true;
	const {members, bench} = teamOrder(view, request);
	for (const [k, slot] of bench.entries()) {
		const name = members[slot].name;
		const entry = request.side.pokemon.find(candidate => identName(candidate.ident) === name);
		const alive = entry && !/\bfnt$/.test(entry.condition);
		mask[4 + k] = Boolean(canSwitch && alive);
	}
	return mask;
}

const view = new PlayerView();
let first = true;
readline.createInterface({input: process.stdin}).on('line', line => {
	try {
		const message = JSON.parse(line);
		if (message.type === 'receive') {
			view.receive(message.text);
			const request = view.request;
			const fresh = message.text.split('\n').some(part => part.startsWith('|request|') && part !== '|request|null');
			if (!fresh || !request || request.wait) {
				process.stdout.write(JSON.stringify({type: 'none'}) + '\n');
				return;
			}
			const observation = view.observation();
			const mask = requestMask(view, request, view.requestKind);
			if (view.requestKind === 'move' && view.trapHolds()) mask.fill(false, 4);
			if (mask.some((value, i) => value !== observation.legal_actions[i])) {
				throw new Error('Observed action mask differs from the request');
			}
			process.stdout.write(JSON.stringify({type: 'decision', observation, reset: first}) + '\n');
			first = false;
		} else if (message.type === 'action') {
			process.stdout.write(JSON.stringify({choice: learnerChoice(view, view.request, message.action)}) + '\n');
		}
	} catch (error) {
		process.stdout.write(JSON.stringify({type: 'fatal', error: error.stack}) + '\n');
	}
});
