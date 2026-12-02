// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The TeraWorld NPC population head: 64 agent states in, one activity per agent out.
 *
 * This is deliberately a **TeraWorld** head, not a Unity one. The training labels are the
 * simulator's own `scheduleFor(hour, role)` transitions from `@maiiam/arcade-engine`, recorded
 * across roles and a full day; the input is a 64-channel state encoding that the simulation can
 * produce for each citizen. The ANE runs all 64 agents in one `64 → 64` convolution, which is the
 * shape `lowerNpcPopulation` already owns.
 *
 * The head predicts an **activity** from the seven lanes the current TeraWorld schedule emits
 * (asleep, home, breakfast, work, errand, socialising, roaming). It does not invent dialogue, a
 * target, or authority; the world still validates whatever the activity turns into. That keeps the
 * trained artifact inside the same closed decision set as the Yare proposal path.
 */
import { lowerAceDense, type AceBucket, type AceDenseProgram } from './ace';
import { lowerNpcPopulation } from './ace-primitives';

/** Mirrors `@maiiam/arcade-engine`'s `ROLES` order. Duplicated to keep Yare dependency-free. */
export const NPC_ROLES = [
  'labourer',
  'merchant',
  'artisan',
  'guard',
  'clerk',
  'healer',
  'hunter',
  'drifter',
] as const;
export type NpcRole = (typeof NPC_ROLES)[number];

/** Mirrors the simulation's `Activity` union, in the order the population head emits. */
export const NPC_ACTIVITIES = [
  'asleep',
  'home',
  'breakfast',
  'work',
  'errand',
  'socialising',
  'roaming',
  'patrol',
] as const;
export type NpcActivity = (typeof NPC_ACTIVITIES)[number];

export const NPC_NEEDS = [
  'hunger',
  'thirst',
  'energy',
  'warmth',
  'social',
  'hygiene',
  'fun',
  'safety',
] as const;
export type NpcNeed = (typeof NPC_NEEDS)[number];

/** The feature layout is fixed so a training script and the runtime cannot silently disagree. */
export const NPC_STATE_CHANNELS = 64;
export const NPC_POPULATION = 64;

export interface NpcPopulationState {
  readonly role: NpcRole;
  readonly activity: NpcActivity;
  readonly previousActivity?: NpcActivity;
  readonly needs?: Partial<Record<NpcNeed, number>>;
  readonly hour: number;
  /** People within the decision radius. */
  readonly nearby?: number;
  /** Normalised weather index in [0, 1]. */
  readonly weather?: number;
  readonly stuckSeconds?: number;
  readonly health?: number;
  readonly following?: boolean;
  readonly hasTask?: boolean;
  readonly inside?: boolean;
  readonly inVehicle?: boolean;
  readonly tera?: readonly [number, number, number, number];
  /** Ma'at reading: truth, balance, order, justice. */
  readonly maat?: readonly [number, number, number, number];
  /** Eight skill tiers, already normalised to [0, 1]. */
  readonly skills?: readonly number[];
}
export interface NpcPopulationArtifact {
  readonly kind: 'npc-population';
  readonly inputChannels: typeof NPC_STATE_CHANNELS;
  readonly population: typeof NPC_POPULATION;
  readonly activities: readonly NpcActivity[];
  /** Row-major `[activities][64]`; no bias lane, the last input channel is the constant 1. */
  readonly weight: readonly number[];
  readonly trainedOn: {
    readonly world: string;
    readonly simulation: string;
    readonly nTrain: number;
    readonly nHeldout: number;
  };
  readonly heldOutMetrics?: {
    readonly accuracy: number;
    readonly majorityAccuracy: number;
    readonly roleHeldOutAccuracy?: number;
  };
  readonly trainedAt?: string;
  readonly note?: string;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));
const finite = (value: unknown, what: string): number => {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`npc population: ${what} must be a finite number.`);
  }
  return value;
};

const oneHot = (
  out: Float32Array,
  offset: number,
  labels: readonly string[],
  value: string,
  what: string,
): void => {
  const index = labels.indexOf(value);
  if (index < 0) throw new Error(`npc population: unknown ${what} '${value}'.`);
  out[offset + index] = 1;
};
/**
 * Encode one citizen into 64 channels. The layout is:
 *
 * | channels | meaning |
 * |---|---|
 * | 0–7 | role one-hot |
 * | 8–15 | current activity one-hot |
 * | 16–23 | previous activity one-hot |
 * | 24–31 | eight needs, normalised |
 * | 32–33 | sin/cos of the hour |
 * | 34–37 | day part one-hot (night, morning, afternoon, evening) |
 * | 38 | minute phase (reserved; 0 at a tick boundary) |
 * | 39 | constant 1 (the head's bias lane) |
 * | 40–47 | nearby, weather, stuck, health, following, task, inside, vehicle |
 * | 48–55 | TERA then Ma'at |
 * | 56–63 | eight skill tiers |
 */
export function encodeNpcPopulationState(state: NpcPopulationState): Float32Array {
  const out = new Float32Array(NPC_STATE_CHANNELS);
  oneHot(out, 0, NPC_ROLES, state.role, 'role');
  oneHot(out, 8, NPC_ACTIVITIES, state.activity, 'activity');
  oneHot(out, 16, NPC_ACTIVITIES, state.previousActivity ?? state.activity, 'previousActivity');
  for (let i = 0; i < NPC_NEEDS.length; i++) {
    out[24 + i] = clamp01(finite(state.needs?.[NPC_NEEDS[i]!] ?? 0.5, `needs.${NPC_NEEDS[i]!}`));
  }
  const hour = ((finite(state.hour, 'hour') % 24) + 24) % 24;
  out[32] = Math.sin((2 * Math.PI * hour) / 24);
  out[33] = Math.cos((2 * Math.PI * hour) / 24);
  const dayPart = hour < 5 ? 0 : hour < 12 ? 1 : hour < 17 ? 2 : 3;
  out[34 + dayPart] = 1;
  out[39] = 1;
  out[40] = clamp01(finite(state.nearby ?? 0, 'nearby') / 8);
  out[41] = clamp01(finite(state.weather ?? 0, 'weather'));
  out[42] = clamp01(finite(state.stuckSeconds ?? 0, 'stuckSeconds') / 60);
  out[43] = clamp01(finite(state.health ?? 100, 'health') / 100);
  out[44] = state.following ? 1 : 0;
  out[45] = state.hasTask ? 1 : 0;
  out[46] = state.inside ? 1 : 0;
  out[47] = state.inVehicle ? 1 : 0;
  for (let i = 0; i < 4; i++) {
    out[48 + i] = clamp01(finite(state.tera?.[i] ?? 0.5, `tera[${i}]`));
    out[52 + i] = clamp01(finite(state.maat?.[i] ?? 0.5, `maat[${i}]`));
  }
  for (let i = 0; i < 8; i++) out[56 + i] = clamp01(finite(state.skills?.[i] ?? 0, `skills[${i}]`));
  return out;
}

/** Flatten up to 64 states into the channel-major `[64 channels][64 agents]` ANE input. */
export function npcPopulationInput(states: readonly NpcPopulationState[]): Float32Array {
  if (states.length > NPC_POPULATION) {
    throw new Error(`npc population: at most ${NPC_POPULATION} states per batch, got ${states.length}.`);
  }
  const out = new Float32Array(NPC_STATE_CHANNELS * NPC_POPULATION);
  for (let agent = 0; agent < states.length; agent++) {
    const encoded = encodeNpcPopulationState(states[agent]!);
    for (let channel = 0; channel < NPC_STATE_CHANNELS; channel++) {
      out[channel * NPC_POPULATION + agent] = encoded[channel]!;
    }
  }
  return out;
}

const isFiniteArray = (value: unknown, length: number): value is number[] =>
  Array.isArray(value) &&
  value.length === length &&
  value.every((entry) => typeof entry === 'number' && Number.isFinite(entry));

export function parseNpcPopulationArtifact(value: unknown): NpcPopulationArtifact {
  if (!value || typeof value !== 'object') {
    throw new Error('npc population: artifact must be an object.');
  }
  const artifact = value as Record<string, unknown>;
  if (artifact.kind !== 'npc-population') {
    throw new Error("npc population: kind must be 'npc-population'.");
  }
  if (artifact.inputChannels !== NPC_STATE_CHANNELS || artifact.population !== NPC_POPULATION) {
    throw new Error(
      `npc population: artifact must declare ${NPC_STATE_CHANNELS} input channels and ${NPC_POPULATION} agents.`,
    );
  }
  if (!Array.isArray(artifact.activities) || artifact.activities.length < 1) {
    throw new Error('npc population: activities must be a non-empty array.');
  }
  const activities: NpcActivity[] = [];
  for (const label of artifact.activities) {
    if (typeof label !== 'string' || !(NPC_ACTIVITIES as readonly string[]).includes(label)) {
      throw new Error(`npc population: '${String(label)}' is not a TeraWorld activity.`);
    }
    if (activities.includes(label as NpcActivity)) {
      throw new Error(`npc population: duplicate activity '${label}'.`);
    }
    activities.push(label as NpcActivity);
  }
  if (!isFiniteArray(artifact.weight, activities.length * NPC_STATE_CHANNELS)) {
    throw new Error(`npc population: weight must contain activities * ${NPC_STATE_CHANNELS} finite numbers.`);
  }
  const trainedOn = artifact.trainedOn as
    { world?: unknown; simulation?: unknown; nTrain?: unknown; nHeldout?: unknown } | undefined;
  if (!trainedOn || typeof trainedOn.world !== 'string' || typeof trainedOn.simulation !== 'string') {
    throw new Error('npc population: trainedOn.world and trainedOn.simulation are required.');
  }
  return {
    kind: 'npc-population',
    inputChannels: NPC_STATE_CHANNELS,
    population: NPC_POPULATION,
    activities,
    weight: artifact.weight,
    trainedOn: {
      world: trainedOn.world,
      simulation: trainedOn.simulation,
      nTrain: typeof trainedOn.nTrain === 'number' ? trainedOn.nTrain : 0,
      nHeldout: typeof trainedOn.nHeldout === 'number' ? trainedOn.nHeldout : 0,
    },
    ...(artifact.heldOutMetrics && typeof artifact.heldOutMetrics === 'object'
      ? { heldOutMetrics: artifact.heldOutMetrics as NpcPopulationArtifact['heldOutMetrics'] }
      : {}),
    ...(typeof artifact.trainedAt === 'string' ? { trainedAt: artifact.trainedAt } : {}),
    ...(typeof artifact.note === 'string' ? { note: artifact.note } : {}),
  };
}

/** Lower the trained 64-agent activity head; actions are padded to a multiple of eight by Ace. */
export function lowerNpcPopulationArtifact(
  artifact: NpcPopulationArtifact,
  options: { name?: string } = {},
): AceDenseProgram {
  return lowerNpcPopulation({
    ...(options.name ? { name: options.name } : { name: 'teraworld_npc_population' }),
    inputChannels: NPC_STATE_CHANNELS,
    actionChannels: artifact.activities.length,
    weight: artifact.weight,
  });
}

export interface NpcPopulationRead {
  readonly activity: NpcActivity;
  readonly index: number;
  readonly probability: number;
  readonly scores: readonly number[];
}

/** Read one agent's activity from the channel-major `[actions][64 agents]` output. */
export function readNpcPopulation(
  output: ArrayLike<number>,
  artifact: NpcPopulationArtifact,
  agentIndex: number,
): NpcPopulationRead {
  if (!Number.isInteger(agentIndex) || agentIndex < 0 || agentIndex >= NPC_POPULATION) {
    throw new Error(`npc population: agentIndex must be in [0, ${NPC_POPULATION}).`);
  }
  const actions = artifact.activities.length;
  if (output.length < actions * NPC_POPULATION) {
    throw new Error(
      `npc population: output has ${output.length} values; expected at least ${actions * NPC_POPULATION}.`,
    );
  }
  const logits = Array.from(
    { length: actions },
    (_, index) => output[index * NPC_POPULATION + agentIndex] ?? 0,
  );
  const max = Math.max(...logits);
  const exps = logits.map((logit) => Math.exp(logit - max));
  const total = exps.reduce((sum, value) => sum + value, 0);
  const scores = exps.map((value) => (total > 0 ? value / total : 0));
  let best = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i]! > scores[best]!) best = i;
  return {
    activity: artifact.activities[best]!,
    index: best,
    probability: scores[best]!,
    scores,
  };
}

/** Lower-level helper for hosts that want the raw dense program rather than the Npc wrapper. */
export function lowerNpcPopulationRaw(
  artifact: NpcPopulationArtifact,
  bucket: AceBucket = 64,
): AceDenseProgram {
  return lowerAceDense({
    name: 'teraworld_npc_population_raw',
    bucket,
    inputChannels: NPC_STATE_CHANNELS,
    layers: [
      {
        weight: artifact.weight,
        inChannels: NPC_STATE_CHANNELS,
        outChannels: Math.ceil(artifact.activities.length / 8) * 8,
      },
    ],
  });
}
