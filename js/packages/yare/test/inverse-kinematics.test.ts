// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import {
  chirality,
  frDist,
  makeReg,
  mejiIndex,
  nu,
  oduIndex,
  resonantIntegrity,
} from '@aamt/vortex-vm';
import { verifyReceipt } from '@aamt/receipts';
import {
  buildInverseWitnessReceipt,
  compile,
  invertYareStep,
  solveInverseTera,
  type TeraReg,
} from '../src/index';

describe('Dually-Flat Riemannian Inverse Kinematics & Cryptographic Pre-Image Synthesis', () => {
  it('synthesizes a TeraReg satisfying simultaneous kappa, Fisher-Rao distance, Resonant Integrity, Meji orthant, and chirality constraints to < 1e-12 residual', () => {
    const anchor = makeReg([0.75, 0.65, 0.35, 0.25]);
    const targetKappa = 0.035;
    const targetFrDistance = 0.85;
    const targetRi = 0.38;
    const targetMeji = 0b1100; // T >= 0.5, E >= 0.5, R < 0.5, A < 0.5 (cell 12)
    const targetChirality = 1;

    const sol = solveInverseTera({
      targetKappa,
      anchor,
      targetFrDistance,
      targetRi,
      targetMeji,
      targetChirality,
      tolerance: 1e-13,
    });

    expect(sol.converged).toBe(true);
    expect(sol.residualNorm).toBeLessThan(1e-12);
    expect(Math.abs(nu(sol.register.v, targetKappa))).toBeLessThan(1e-12);
    expect(Math.abs(frDist(sol.register, anchor) - targetFrDistance)).toBeLessThan(1e-12);
    expect(Math.abs(resonantIntegrity(sol.register) - targetRi)).toBeLessThan(1e-12);
    expect(mejiIndex(sol.register)).toBe(targetMeji);
    expect(chirality(sol.register)).toBe(targetChirality);
  });

  it('synthesizes a TeraReg inside a specific 8-bit Odu cell (0..255) on Sigma_kappa', () => {
    const targetOdu = 0b11_10_01_00; // quartiles [3, 2, 1, 0] -> Odu 228
    const targetKappa = 0.025;
    const anchor = makeReg([0.8, 0.6, 0.4, 0.2]);

    const sol = solveInverseTera({
      targetKappa,
      targetOdu,
      anchor,
      targetFrDistance: 0.42,
      tolerance: 1e-13,
    });

    expect(sol.converged).toBe(true);
    expect(oduIndex(sol.register)).toBe(targetOdu);
    expect(Math.abs(nu(sol.register.v, targetKappa))).toBeLessThan(1e-12);
    expect(Math.abs(frDist(sol.register, anchor) - 0.42)).toBeLessThan(1e-12);
  });

  it('inverts a compiled Yare geodesic + mirror program to find the exact pre-image register s_0 and signs an Ed25519 @aamt/receipts witness', async () => {
    const src = `
      module inverse_test
      lens technical = (thought, energy, resonance, action)

      fn drift_and_reflect(s: tera<technical>, pole: tera<technical>) -> tera<technical> {
        let step1 = geodesic(s, pole, 0.4)
        let step2 = mirror(step1)
        return geodesic(step2, pole, 0.25)
      }
    `;

    const compiled = compile(src);
    expect(compiled.ok).toBe(true);
    if (!compiled.ok) return;

    const fn = compiled.module.functions[0]!;
    const pole = makeReg([0.82, 0.24, 0.71, 0.39]);
    const trueSecretInput = makeReg([0.31, 0.74, 0.58, 0.66]);

    // Forward-evaluate the secret input to obtain a reachable target state
    const { result: forwardTarget } = await buildInverseWitnessReceipt(fn, [trueSecretInput, pole]);
    const targetReg = forwardTarget as TeraReg;

    // Now invert `drift_and_reflect(s_0, pole) = targetReg` starting only from a generic guess!
    const neutralGuess = makeReg([0.5, 0.5, 0.5, 0.5]);
    const inv = invertYareStep(fn, targetReg, {
      solveParamIndex: 0,
      fixedArgs: [neutralGuess, pole],
      tolerance: 1e-13,
    });

    expect(inv.converged).toBe(true);
    expect(inv.outputFrDistance).toBeLessThan(1e-12);
    expect(frDist(inv.preimage, trueSecretInput)).toBeLessThan(1e-11);

    // Seal the synthesized pre-image into an Ed25519-signed witness receipt and verify it
    const witness = await buildInverseWitnessReceipt(fn, [inv.preimage, pole]);
    const verdict = await verifyReceipt(witness.signedReceipt, witness.publicKey);
    expect(verdict.ok).toBe(true);
    expect(verdict.idMatches).toBe(true);
    expect(verdict.signatureValid).toBe(true);
    expect(frDist(witness.result as TeraReg, targetReg)).toBeLessThan(1e-12);
  });
});
