// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Receipts (guide F1). The tests that matter are the ones about *distrust*: an edited body must fail,
 * an attacker who recomputes the id must still fail, and a receipt that says it cannot replay must not
 * be run through a comparison that pretends otherwise.
 */
import { beforeAll, describe, expect, it } from 'vitest';
import {
  ReceiptError,
  assertReceipt,
  canonical,
  exportPublicKey,
  generateReceiptKey,
  importPublicKey,
  outcomeIdentity,
  publicKeyFingerprint,
  receiptId,
  replayVerdict,
  signReceipt,
  verifyReceipt,
  type Receipt,
} from '../src/receipt';

const receipt = (over: Partial<Receipt> = {}): Receipt => ({
  code: 'sha384:aaaa',
  inputs: 'sha384:bbbb',
  weights: [],
  outcome: { kind: 'value', id: 'sha384:cccc', exact: 'sha384:cccc' },
  cost: 12,
  features: ['core'],
  replay: 'exact',
  backend: 'machine',
  at: 1_700_000_000_000,
  ...over,
});

describe('the canonical encoding', () => {
  it('sorts keys, so two producers of the same run agree byte for byte', () => {
    expect(canonical({ b: 1, a: 2 })).toBe('{"a":2,"b":1}');
    const one = receipt();
    const two: Receipt = {
      at: one.at,
      backend: one.backend,
      replay: one.replay,
      features: one.features,
      cost: one.cost,
      outcome: one.outcome,
      weights: one.weights,
      inputs: one.inputs,
      code: one.code,
    };
    expect(canonical(one)).toBe(canonical(two));
  });

  it('drops undefined fields rather than writing null for them', () => {
    expect(canonical({ a: 1, b: undefined })).toBe('{"a":1}');
  });

  it('keeps array order, because an array order is part of the value', () => {
    expect(canonical(['b', 'a'])).toBe('["b","a"]');
  });

  it('gives the same identity to the same receipt and a different one when a field moves', async () => {
    expect(await receiptId(receipt())).toBe(await receiptId(receipt()));
    expect(await receiptId(receipt())).not.toBe(await receiptId(receipt({ cost: 13 })));
    expect(await receiptId(receipt())).toMatch(/^sha384:[0-9a-f]{96}$/);
  });
});

describe('signing and verifying', () => {
  let key: CryptoKeyPair;
  beforeAll(async () => {
    key = await generateReceiptKey();
  });

  it('round-trips a receipt', async () => {
    const signed = await signReceipt(receipt(), key);
    const v = await verifyReceipt(signed, key.publicKey);
    expect(v.ok).toBe(true);
    expect(v.idMatches).toBe(true);
    expect(v.signatureValid).toBe(true);
    expect(signed.id).toBe(await receiptId(receipt()));
    expect(signed.key).toBe(await publicKeyFingerprint(key.publicKey));
  });

  it('catches an edited body', async () => {
    const signed = await signReceipt(receipt(), key);
    const edited = { ...signed, receipt: { ...signed.receipt, cost: 1 } };
    const v = await verifyReceipt(edited, key.publicKey);
    expect(v.ok).toBe(false);
    expect(v.idMatches).toBe(false);
    expect(v.signatureValid).toBe(false);
    expect(v.why).toContain('edited');
  });

  it('catches an attacker who edits the body *and* recomputes the id', async () => {
    // This is the case a verifier that trusts the stored id would wave through.
    const signed = await signReceipt(receipt(), key);
    const body = { ...signed.receipt, cost: 1 };
    const forged = { ...signed, receipt: body, id: await receiptId(body) };
    const v = await verifyReceipt(forged, key.publicKey);
    expect(v.idMatches).toBe(true);
    expect(v.signatureValid).toBe(false);
    expect(v.ok).toBe(false);
    expect(v.why).toContain('signature');
  });

  it('catches a receipt signed by somebody else', async () => {
    const other = await generateReceiptKey();
    const signed = await signReceipt(receipt(), other);
    expect((await verifyReceipt(signed, key.publicKey)).ok).toBe(false);
  });

  it('treats a malformed signature as a failure, not as a thrown exception', async () => {
    const signed = await signReceipt(receipt(), key);
    const v = await verifyReceipt({ ...signed, sig: 'not-base64url!!' }, key.publicKey);
    expect(v.ok).toBe(false);
    expect(v.signatureValid).toBe(false);
  });

  it('verifies against an exported and re-imported public key', async () => {
    const signed = await signReceipt(receipt(), key);
    const text = await exportPublicKey(key.publicKey);
    expect((await verifyReceipt(signed, await importPublicKey(text))).ok).toBe(true);
  });
});

describe('what a receipt must not claim', () => {
  it('refuses a receipt with no code, inputs or backend', () => {
    expect(() => assertReceipt(receipt({ code: '' }))).toThrow(ReceiptError);
    expect(() => assertReceipt(receipt({ inputs: '' }))).toThrow(/inputs/);
    expect(() => assertReceipt(receipt({ backend: '' }))).toThrow(/backend/);
  });

  it('refuses a negative or non-finite cost', () => {
    expect(() => assertReceipt(receipt({ cost: -1 }))).toThrow(/cost/);
    expect(() => assertReceipt(receipt({ cost: NaN }))).toThrow(/cost/);
  });

  it('refuses a receipt that cannot replay but carries a machine-exact identity', () => {
    expect(() => assertReceipt(receipt({ replay: 'none' }))).toThrow(/must not carry/);
  });

  it('refuses a receipt that claims exact replay without the identity it claims', () => {
    expect(() => assertReceipt(receipt({ outcome: { kind: 'value', id: 'sha384:c' } }))).toThrow(/must carry/);
  });

  it('accepts a refusal, which has no identity to carry', () => {
    expect(() => assertReceipt(receipt({ replay: 'exact', outcome: { kind: 'refused', why: 'out of budget' } }))).not.toThrow();
  });

  it('will not sign what it would refuse', async () => {
    const key = await generateReceiptKey();
    await expect(signReceipt(receipt({ cost: -1 }), key)).rejects.toThrow(/cost/);
  });
});

describe('replay', () => {
  it('is identical when the results match, and reports the machine-exact identity too', () => {
    const v = replayVerdict(receipt(), receipt());
    expect(v.verdict).toBe('identical');
    expect(v.exactToo).toBe(true);
  });

  it('differs when the outcome identity moved', () => {
    const v = replayVerdict(receipt(), receipt({ outcome: { kind: 'value', id: 'sha384:dddd', exact: 'sha384:dddd' } }));
    expect(v.verdict).toBe('differs');
    expect(v.exactToo).toBe(false);
  });

  it('compares the projection for an integer receipt and says so', () => {
    const v = replayVerdict(receipt({ replay: 'integer' }), receipt({ replay: 'integer' }));
    expect(v.verdict).toBe('identical');
    expect(v.why).toContain('projection');
  });

  it('refuses to pretend a receipt that cannot replay has replayed', () => {
    const v = replayVerdict(receipt({ replay: 'none', outcome: { kind: 'value', id: 'sha384:c' } }), receipt());
    expect(v.verdict).toBe('not-replayable');
    expect(v.why).toContain('none');
  });

  it('identifies a refusal by its reason, so two different refusals are not the same run', () => {
    const a = receipt({ outcome: { kind: 'refused', why: 'out of budget' } });
    const b = receipt({ outcome: { kind: 'refused', why: 'not permitted' } });
    expect(outcomeIdentity(a.outcome)).toBe('refused:out of budget');
    expect(replayVerdict(a, a).verdict).toBe('identical');
    expect(replayVerdict(a, b).verdict).toBe('differs');
  });

  it('reports no exact comparison when neither receipt carries one', () => {
    const v = replayVerdict(receipt({ replay: 'integer' }), receipt({ replay: 'integer' }));
    expect(v.exactToo).toBe(true); // both carry the same `exact` here
    const bare = receipt({ replay: 'integer', outcome: { kind: 'value', id: 'sha384:c' } });
    expect(replayVerdict(bare, bare).exactToo).toBeUndefined();
  });
});
