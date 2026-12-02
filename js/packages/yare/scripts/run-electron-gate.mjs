// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Run Yare's GPU gate inside Electron, the runtime MaiiaM OS ships.
 *
 *   pnpm --filter @aamt/yare gpu:gate:electron
 *
 * Bundles `electron/entry.ts` (and through it `gate-core.ts`) for a renderer, into
 * a temporary directory, then launches Electron over it. Prints the gate's JSON
 * report and exits with its code, so it is usable as a CI check.
 *
 * esbuild and electron live under apps/desktop in this workspace, not at the root,
 * so they are resolved by path, as vortex-vm's `run-gpu-gate.mjs` does.
 */
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { existsSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, '..', '..', '..');
const desktop = join(repo, 'apps/desktop/node_modules');
const esbuildPath = join(desktop, 'esbuild');
const electronBin = join(desktop, '.bin/electron');
for (const p of [esbuildPath, electronBin])
  if (!existsSync(p)) {
    console.error(`cannot find ${p}`);
    process.exit(2);
  }
const { build } = createRequire(join(repo, 'package.json'))(esbuildPath);

const out = mkdtempSync(join(tmpdir(), 'yare-gate-'));
try {
  const bundle = join(out, 'gate.js');
  await build({
    entryPoints: [join(here, 'electron/entry.ts')],
    bundle: true,
    format: 'iife',
    globalName: '__yareGate',
    platform: 'browser',
    target: 'chrome130',
    outfile: bundle,
    logLevel: 'warning',
  });
  const res = spawnSync(electronBin, [join(here, 'electron/main.cjs'), ...process.argv.slice(2), bundle], {
    stdio: ['ignore', 'inherit', 'inherit'],
  });
  process.exitCode = res.status ?? 3;
} finally {
  rmSync(out, { recursive: true, force: true });
}
