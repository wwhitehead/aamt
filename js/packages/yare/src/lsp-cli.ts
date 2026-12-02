#!/usr/bin/env tsx
// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * `yare-lsp` — the editor entry point, and nothing else.
 *
 * ## Why this file exists
 *
 * `lsp.ts` used to carry its own bootstrap, guarded by
 *
 * ```ts
 * if (import.meta.url === `file://${process.argv[1]}`) startLspServer()
 * ```
 *
 * which is a **top-level side effect** as far as a bundler is concerned. Rollup and Vite cannot prove that
 * the comparison is false in the desktop app — `import.meta.url` is a real value at build time and they
 * are not going to reason about `process.argv` — so the whole JSON-RPC server shipped inside the packaged
 * `app.asar` and nothing in the OS ever called it. A screen's worth of dead weight, discovered by
 * looking for what the app actually contained rather than by reading a manifest.
 *
 * Splitting the entry point is the fix, and it is the only fix: the guard cannot be made tree-shakeable
 * from inside, because the problem is that it *is* a call the bundler must keep. Here the call is
 * unconditional and at the top level of a file that **nothing imports**. Nothing imports it, so it is not
 * in the graph, so `lsp.ts` has no side effect and `export * from './lsp'` becomes droppable.
 *
 * The two ways to use Yare from an editor are unaffected: an LSP client spawns this binary, and anything
 * embedding Yare in a host process imports `YareLanguageService` from `@aamt/yare` directly.
 */
import { startLspServer } from './lsp';

startLspServer();
