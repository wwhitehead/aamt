// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Run the WGSL gate on real hardware.
 *
 * Bundles the gate with esbuild, then launches Electron over it. Electron rather
 * than a headless browser because MaiiaM OS ships as an Electron app: this must
 * validate the runtime the platform actually uses.
 *
 * Exits non-zero when the gate fails, so it is usable as a CI check.
 */
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { existsSync } from 'node:fs';

const here = dirname(fileURLToPath(import.meta.url));
const gpuDir = join(here, 'gpu');
const repo = join(here, '..', '..', '..');

// esbuild and electron both live under apps/desktop in this workspace rather than at
// the root, so they are resolved by path instead of by bare specifier. A bare
// `import 'esbuild'` here fails with ERR_MODULE_NOT_FOUND, which is a confusing way
// to learn that a monorepo did not hoist.
const desktop = join(repo, 'apps/desktop/node_modules');
const require_ = createRequire(join(repo, 'package.json'));
const esbuildPath = join(desktop, 'esbuild');
if (!existsSync(esbuildPath)) {
  console.error(`cannot find esbuild at ${esbuildPath}`);
  process.exit(2);
}
const { build } = require_(esbuildPath);

await build({
  entryPoints: [join(gpuDir, 'entry.ts')],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: 'chrome120',
  outfile: join(gpuDir, 'gate.bundle.js'),
  logLevel: 'warning',
});

// Prefer the workspace's electron, fall back to whatever is on PATH.
const electronBin = join(repo, 'apps/desktop/node_modules/.bin/electron');
const res = spawnSync(electronBin, [join(gpuDir, 'main.cjs')], { stdio: 'inherit' });
process.exit(res.status ?? 1);
