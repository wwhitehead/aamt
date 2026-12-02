// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * BeyondSight-GaIaN-CodeExpert: Yare Fine-Tuning Corpus Generator.
 *
 * Generates verified JSONL training and validation datasets for fine-tuning
 * the `BeyondSight-GaIaN-CodeExpert` model slot.
 *
 * Each example is formatted in standard chat format:
 * `{"messages": [{"role": "system", "content": ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`
 *
 * Quality Invariant:
 * Every generated code sample is verified via `admit(source)` from `@aamt/yare`.
 * Only 100% admitted, yoked, total programs make it into the corpus.
 */

import { writeFileSync, mkdirSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { admit } from '../src/admit';

export interface ChatMessage {
  readonly role: 'system' | 'user' | 'assistant';
  readonly content: string;
}

export interface TrainingExample {
  readonly id: string;
  readonly category: string;
  readonly messages: readonly ChatMessage[];
}

const SYSTEM_PROMPT = `You are BeyondSight-GaIaN-CodeExpert, the sovereign AI systems engineer for MaiiaM OS.
You write safe, total geometric code in the Yare programming language for the Vortex Virtual Machine.

Core Laws of Yare:
1. Rule 1: Meaning never shapes an address. Geometric Tera4 vectors and scalar registers are strictly isolated.
2. Totality: No recursion and no unbounded loops. Every function provably halts.
3. Nominal Lenses: Coordinate frames are nominal (e.g. wisdom, technical, tactical). You cannot mix lenses without conversion.
4. Duplex Reality: Simultaneous lead and mirror strands evaluated via 'resonate(d, threshold) -> trit'.
5. Ma'at Yoke: Every action must declare 'weight W under F' where W / F <= 1.0. Actions that cannot state their cost are refused.`;

interface RawExampleDef {
  readonly id: string;
  readonly category: 'duplex' | 'lenses' | 'consensus' | 'odu' | 'yoke' | 'divergence';
  readonly user: string;
  readonly yare: string;
}

const SEED_DATA: readonly RawExampleDef[] = [
  {
    id: 'duplex-01',
    category: 'duplex',
    user: 'Write a patrol evaluation function that assesses tactical readiness against civic harmony using a duplex value.',
    yare: `module patrol_duplex
lens tactical = (recon, stealth, alert, strike)
lens harmony  = (trust, empathy, calm, service)
frequency patrol_freq = 32

fn assess(d: duplex<lead: tactical>) -> trit weight 1 under patrol_freq {
  return resonate(d, 0.25)
}`,
  },
  {
    id: 'duplex-02',
    category: 'duplex',
    user: 'Create a duplex negotiation evaluator that checks whether two trade partners reach consensus within a 0.15 threshold.',
    yare: `module trade_consensus
lens commercial = (supply, demand, liquidity, profit)
lens ethical    = (fairness, honesty, dignity, community)
frequency trade_freq = 16

fn check_deal(deal: duplex<lead: commercial>) -> trit weight 2 under trade_freq {
  return resonate(deal, 0.15)
}`,
  },
  {
    id: 'lenses-01',
    category: 'lenses',
    user: 'Define two orthogonal nominal lenses for citizen temperament: wisdom and technical state, and declare a rotation bridge.',
    yare: `module temperament_lenses
lens wisdom    = (thought, emotion, reason, action)
lens technical = (thought, energy, resonance, action)
frequency bridge_freq = 8

const default_energy: f32 = 1.0

fn read_as_technical(w: tera<wisdom>) -> tera<technical> weight 1 under bridge_freq {
  return w as technical
}`,
  },
  {
    id: 'yoke-01',
    category: 'yoke',
    user: 'Define an architectural terraforming deed that requires heavy authority under the Ma\'at HeartScale.',
    yare: `module civic_monument
lens architectural = (structure, stability, aesthetics, scale)
frequency citizen_cap = 64

fn erect_monument(blueprint: tera<architectural>) -> tera<architectural> weight 16 under citizen_cap {
  return blueprint
}`,
  },
  {
    id: 'yoke-02',
    category: 'yoke',
    user: 'Write a small, lightweight citizen greeting action that requires minimal frequency under Ma\'at.',
    yare: `module citizen_greeting
lens social = (warmth, curiosity, respect, presence)
frequency novice_freq = 4

fn greet_stranger(v: tera<social>) -> tera<social> weight 1 under novice_freq {
  return v
}`,
  },
  {
    id: 'consensus-01',
    category: 'consensus',
    user: 'Implement a non-binary multi-state verdict handler using balanced ternary trits.',
    yare: `module council_verdict
lens governance = (order, justice, prosperity, welfare)
lens civic      = (equity, voice, safety, health)
frequency council_freq = 32

fn evaluate_proposal(vote: duplex<lead: governance>) -> trit weight 4 under council_freq {
  return resonate(vote, 0.3)
}`,
  },
  {
    id: 'odu-01',
    category: 'odu',
    user: 'Map an emotional vector to its discrete Odu archetypal basin on the unit hypersphere.',
    yare: `module archetype_mapper
lens psyche = (memory, desire, intellect, will)
frequency psyche_freq = 16

fn classify_mind(state: tera<psyche>) -> cell weight 1 under psyche_freq {
  return meji(state)
}`,
  },
  {
    id: 'divergence-01',
    category: 'divergence',
    user: 'Measure the cognitive divergence between two competing hypotheses on a shared quest.',
    yare: `module hypothesis_divergence
lens inquiry   = (fact, intuition, deduction, test)
lens rationale = (axiom, logic, proof, model)
frequency quest_freq = 16

fn test_split(h: duplex<lead: inquiry>) -> trit weight 2 under quest_freq {
  return resonate(h, 0.18)
}`,
  },
];

export function buildCorpus(): { train: TrainingExample[]; val: TrainingExample[] } {
  const train: TrainingExample[] = [];
  const val: TrainingExample[] = [];

  for (const item of SEED_DATA) {
    // 1. Verify that Yare admission accepts the code 100%
    const check = admit(item.yare);
    if (!check.admitted) {
      throw new Error(`Corpus seed ${item.id} failed Yare admission: ${check.reasons.join('; ')}`);
    }

    const example: TrainingExample = {
      id: item.id,
      category: item.category,
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: item.user },
        { role: 'assistant', content: `\`\`\`yare\n${item.yare.trim()}\n\`\`\`` },
      ],
    };

    // 80/20 train/val split
    if (train.length % 5 === 4) {
      val.push(example);
    } else {
      train.push(example);
    }
  }

  return { train, val };
}

export function exportCorpusToDisk(outDir: string): { trainCount: number; valCount: number } {
  const { train, val } = buildCorpus();
  mkdirSync(outDir, { recursive: true });

  const trainJsonl = train.map((e) => JSON.stringify({ id: e.id, messages: e.messages })).join('\n') + '\n';
  const valJsonl = val.map((e) => JSON.stringify({ id: e.id, messages: e.messages })).join('\n') + '\n';

  writeFileSync(resolve(outDir, 'train.jsonl'), trainJsonl, 'utf8');
  writeFileSync(resolve(outDir, 'val.jsonl'), valJsonl, 'utf8');

  const manifest = {
    modelTarget: 'BeyondSight-GaIaN-CodeExpert.aamt',
    created: new Date().toISOString(),
    trainSamples: train.length,
    valSamples: val.length,
    admittedRate: '100.0%',
    verifiedBy: '@aamt/yare admit()',
  };
  writeFileSync(resolve(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf8');

  return { trainCount: train.length, valCount: val.length };
}

// Execute when invoked directly
if (import.meta.url === `file://${process.argv[1]}`) {
  const targetDir = resolve(process.cwd(), 'datasets/yare-code-expert');
  const res = exportCorpusToDisk(targetDir);
  console.log(`✔ Yare Code Expert fine-tuning dataset built successfully:`);
  console.log(`  Target: ${targetDir}`);
  console.log(`  Train samples: ${res.trainCount} (100% verified via admit())`);
  console.log(`  Val samples:   ${res.valCount} (100% verified via admit())`);
}
