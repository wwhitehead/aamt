# Exported from MaiiaM OS

This package is a one-way mirror of `packages/yare` in the MaiiaM OS monorepo at commit `f79d1f571603a22064a2867358061bf109b36071`, written by `scripts/export-to-aamt.mts`. Change it there, not here: the next export replaces this folder.

Copied in from elsewhere in MaiiaM:

- `test/fixtures/mind.yare` ← `packages/mind/src/mind.yare`

Left out, and why:

- `test/weights.test.ts` — loads the platform weight bakers from voxel-runtime
- `test/gather.test.ts` — loads the platform weight bakers from voxel-runtime
- `test/ace-minds.test.ts` — needs a LoRA trained on a third-party base model, which is not redistributed here
- `src/style-hypercube-wrangle.ts` — needs the platform container’s style hypercube, which the public @aamt/container does not carry
- `test/style-hypercube-wrangle.test.ts` — tests the module above
- `src/cognitive-hypercube-governor.ts` — needs the platform container’s cognitive hypercube, which the public @aamt/container does not carry
- `test/cognitive-hypercube-governor.test.ts` — tests the module above
- `scripts/demo-innovations.ts` — imports the platform mind package
- `scripts/bench-wasm.ts` — reads mind.yare from the platform mind package
- `scripts/bench-cold.ts` — reads tera.yare from the platform kernel
