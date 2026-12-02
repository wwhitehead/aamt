# TeraWorld NPC population head

**File:** `npc-population-teraworld.json`
**SHA-256:** `de62bc2c785f44dd49b1150176b5ecfcf95c67b27c4cda8808c6d0f931608d25`
**World:** TeraWorld
**Simulation source:** `@maiiam/arcade-engine` `scheduleFor(hour, role)`
**Training:** 1,228 samples; 308 held out
**Held-out activity accuracy:** 0.90798 vs majority 0.24837
**Role-held-out accuracy:** 0.815104 (guard and drifter never seen during that probe)
**Shape:** 7 activity lanes × 64 input channels, padded to 8 lanes by `lowerNpcPopulation`
**Reproduce:** `pnpm ane:npc:train`

This is a **policy distillation** of TeraWorld's own citizen schedule, not a dialogue model and not a
Unity NPC head. Each label is the simulator's next activity for a role at a quarter-hour; each input
is `encodeNpcPopulationState`, the same 64-channel encoder the ANE path uses. The encoder layout is
documented in `packages/yare/src/ace-npc.ts`.

The model has seven real activities (`asleep`, `home`, `breakfast`, `work`, `errand`, `socialising`,
`roaming`) and no `patrol` lane because `scheduleFor` never emits `patrol` for the current roles.
The artifact has no LLM binding: it consumes simulation features, not Bonsai hidden states. It
proposes an activity only; the world still validates any action that follows through its own gate.

The training script includes a second probe that holds the `guard` and `drifter` roles out entirely;
that 0.815 figure is the honest cross-role number, while 0.908 is the random held-out split.
