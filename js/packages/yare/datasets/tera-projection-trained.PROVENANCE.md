# Trained TERA / VortexGate projection artifact

**File:** `tera-projection-trained.json`
**SHA-256:** `443c77142dfad665f7b3333bb0f65c9b3b670fcf626d8cbb27d6327994bd66a5`
**Source:** `asamanthinks-platform/packages/voxel-runtime/data/tera-projection-trained.json`
**Trained:** `2026-09-05T22:55:23.231Z`
**Model:** `Bonsai-8B-1bit.aamt` only
**App-facing alias:** `BeyondSight-NightOwl.aamt` (same weight-tensor manifest)
**Training:** 4,767 prompts; 2,400 held out
**Held-out:** probe hit rate 0.7708 vs majority 0.63375; mutual information 0.9827 bits
**Shape:** `hiddenDim = 4096`, `teraDim = 4`, `projectionMatrix = 16384`, `bias = 4`
**Tensor manifest SHA-256:** `bd8913fcf5bf98f73d70724e3c25803e149bac6bea1abcb5016f23f743cfc21c`
**Tensor data SHA-256:** `00696b905cffb6edb051471f49405415e4e5930644c739c2fe5bcb2fa865ffc7`

This is a real trained linear probe, not a synthetic matrix. It is **checkpoint-specific**: its own
note says not to apply it to a different checkpoint's hidden states.

The artifact now carries a `modelBinding` and is typed `kind: "vortex-gate"`. The binding has two
hashes: the SHA-256 of the sorted `name / shape / kind` lines of the checkpoint's 399 weight tensors,
and the SHA-256 of the tensor-data region itself. Bonsai-8B-1bit and NightOwl produce the same
values for both; every one of their 399 tensor blobs is byte-identical. GaIaN and its experts are
also 4096-wide but have a different tensor-data hash, so `assertAceModelCompatibility` refuses them.
Manifest metadata (`__tera_meta__`, `__chat_contract__`) is excluded deliberately: it differs
between Bonsai and NightOwl without changing a single weight.

The ANE lowering path copies the four trained rows into an 8-channel padded projection and applies
the four bias values on the host. The 16-cell Meji gate is the deterministic product-of-bits formula
in `ace-vortex.ts`; it is not a fifth trained matrix. The model bytes themselves are not in this
repository.
