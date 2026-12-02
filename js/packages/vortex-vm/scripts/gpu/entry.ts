// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Renderer entry for the GPU gate.
 *
 * Its only job is to hand `navigator.gpu` to the gate and put the verdict on the
 * page. Kept to two statements so there is no logic here that could disagree with
 * `gpu-gate.ts` — the part worth testing is over there.
 */
import { runGpuGate } from '../gpu-gate';

(window as unknown as { __runGate: () => Promise<unknown> }).__runGate = () => runGpuGate(navigator.gpu as unknown as never);
