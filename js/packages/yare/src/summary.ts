// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * How a compiled module reads back to a caller, without its source.
 *
 * This is the shape `yare_check` and `yare_admit` return, and it is here rather than in the kernel
 * because **both tiers of those tools must answer identically**: the running OS serves them from its
 * MCP host, and the published `aamt` CLI serves them with no kernel at all. A model that learned what
 * `yare_check` returns against the free CLI should not be surprised by the OS's answer.
 *
 * What is deliberately absent is the source. A caller that asked whether a module compiles gets the
 * signatures, the declared position in thought-space, the frozen tensors it reads, and the
 * descriptions its author supplied — everything needed to decide what to do next, and nothing that
 * would let it reconstruct code it does not own.
 */

import type { CompiledModule } from './compile';
import { signatureLine } from './embedding';

export interface FunctionSummary {
  readonly name: string;
  readonly signature: string;
  /** Where the function sits in thought-space. A search key, never an address (design §3). */
  readonly tera?: { readonly lens: string; readonly v: readonly number[] };
  /** The frozen tensors it reads, if any. A function that reads weights is worth noticing. */
  readonly weights?: readonly { readonly tensor: string; readonly kind: string; readonly rows: number; readonly cols: number }[];
  /** The one-line description its author gave it, when one was supplied. */
  readonly doc?: string;
}

export interface ModuleSummary {
  readonly name: string;
  readonly functions: readonly FunctionSummary[];
}

export function summarizeModule(mod: CompiledModule, docs: Readonly<Record<string, string>> = {}): ModuleSummary {
  return {
    name: mod.name,
    functions: mod.functions.map((f) => ({
      name: f.name,
      signature: signatureLine({ module: mod.name, name: f.name, params: f.params, result: f.result }),
      ...(f.tera ? { tera: { lens: f.tera.lens, v: [...f.tera.v] } } : {}),
      ...(f.weights?.length
        ? { weights: f.weights.map((w) => ({ tensor: w.tensor, kind: w.kind, rows: w.rows, cols: w.cols })) }
        : {}),
      ...(docs[f.name] !== undefined ? { doc: docs[f.name]! } : {}),
    })),
  };
}
