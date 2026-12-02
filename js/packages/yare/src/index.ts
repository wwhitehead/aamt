// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `@aamt/yare` — the MaiiaM geometric language (docs/yare/DESIGN.md).
 *
 * Phase 1: lenses, constants, frequencies and total, straight-line functions over
 * every existing Vortex opcode.
 *
 * - {@link compile} — parse and check; emit Vortex bytecode per function.
 * - {@link emitTypeScript} — the optimized TypeScript module for a compiled module.
 * - {@link runOnMachine} / {@link toFunction} — the two execution paths that
 *   `test/parity.test.ts` holds to bit-identical results.
 */

export type { TeraReg } from '@aamt/vortex-vm';
export * from './syntax';
export * from './builtins';
export * from './proposal';
export * from './compile';
export * from './conformance';
export * from './explain';
export * from './lower';
export * from './run';
export * from './substrate';
export * from './admit';
export * from './near';
export * from './embedding';
export * from './pooled-embedder';
export * from './search';
export * from './wgsl';
export * from './ace';
export * from './ace-attention';
export * from './ace-draft';
export * from './ace-primitives';
export * from './ace-tera';
export * from './ace-model';
export * from './ace-vortex';
export * from './ace-npc';
export * from './ace-lora';
export * from './weights';
export * from './wasm';
export * from './lsp';
export * from './grammar';
export * from './sealed-bundle';
export * from './guide';
export * from './summary';
export * from './wasm-tera-simd';
export * from './inverse-kinematics';
export * from './ace-moe-fusion';
export * from './ace-tree-draft';
export * from './vortex-to-ane';
export * from './autopoietic-capsule';
export * from './ace-riemannian-trainer';
export * from './sealed-mind';
export * from './navfield-ace-bridge';
export * from './vae-ane-bridge';
export * from './self-distilling-experts';
export * from './split-plane-moe';
export * from './dialectical-tree-speculation';
export * from './layer-skip-self-spec-moe';
export * from './autopoietic-odu-organ';
export * from './cognitive-myelination';
export * from './graphics-types';
export * from './graphics-wrangle';
export * from './pass2-loop-adapter';
export * from './weslyn';
