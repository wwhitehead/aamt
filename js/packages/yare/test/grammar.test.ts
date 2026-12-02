// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { createYareTokenPredicate, YareGrammarTracker, YareTokenConstraint } from '../src/grammar';

describe('Yare Grammar-Constrained Token Decoding', () => {
  it('tracks progression from START through module and lens declarations', () => {
    const tracker = new YareGrammarTracker();
    expect(tracker.getState()).toBe('START');

    // Only 'module' can start a Yare file
    expect(tracker.isTokenValid('fn')).toBe(false);
    expect(tracker.isTokenValid('lens')).toBe(false);
    expect(tracker.isTokenValid('module')).toBe(true);

    expect(tracker.advance('module')).toBe(true);
    expect(tracker.getState()).toBe('MODULE_NAME');

    // Module name must be an identifier
    expect(tracker.isTokenValid('123')).toBe(false);
    expect(tracker.isTokenValid('patrol')).toBe(true);

    expect(tracker.advance('patrol')).toBe(true);
    expect(tracker.getState()).toBe('TOP_LEVEL');

    // At top level, declarations like 'lens' or 'fn' are allowed
    expect(tracker.isTokenValid('lens')).toBe(true);
    expect(tracker.isTokenValid('fn')).toBe(true);
    expect(tracker.isTokenValid('let')).toBe(false); // 'let' belongs inside function body

    // Advance through lens declaration
    expect(tracker.advance('lens')).toBe(true);
    expect(tracker.getState()).toBe('LENS_NAME');
    expect(tracker.advance('wisdom')).toBe(true);
    expect(tracker.getState()).toBe('LENS_EQUALS');
    expect(tracker.advance('=')).toBe(true);
    expect(tracker.getState()).toBe('LENS_LPAREN');
    expect(tracker.advance('(')).toBe(true);
    expect(tracker.getState()).toBe('LENS_AXIS_1');
    expect(tracker.advance('thought')).toBe(true);
    expect(tracker.advance(',')).toBe(true);
    expect(tracker.advance('emotion')).toBe(true);
    expect(tracker.advance(',')).toBe(true);
    expect(tracker.advance('reason')).toBe(true);
    expect(tracker.advance(',')).toBe(true);
    expect(tracker.advance('action')).toBe(true);
    expect(tracker.advance(')')).toBe(true);
    expect(tracker.getState()).toBe('TOP_LEVEL');
  });

  it('generates token predicate that masks invalid vocabulary tokens', () => {
    const vocab = ['module', 'while', 'for', 'class', 'import', 'patrol', 'fn', 'lens', '{', '}'];
    // When text is empty, only 'module' is allowed
    const pred1 = createYareTokenPredicate(vocab, '');
    expect(pred1(0)).toBe(true);  // 'module'
    expect(pred1(1)).toBe(false); // 'while' (banned in Yare)
    expect(pred1(6)).toBe(false); // 'fn' (cannot start file)

    // When text is 'module patrol\n'
    const pred2 = createYareTokenPredicate(vocab, 'module patrol\n');
    expect(pred2(6)).toBe(true);  // 'fn'
    expect(pred2(7)).toBe(true);  // 'lens'
    expect(pred2(1)).toBe(false); // 'while' (illegal)
    expect(pred2(3)).toBe(false); // 'class' (illegal)
  });

  it('advances a stateful constraint across generated pieces', () => {
    const vocab = ['module', 'patrol', 'fn', 'lens', 'let', '=', '(', ')', '{', '}', 'thought', ',', 'emotion', 'reason', 'action'];
    const c = new YareTokenConstraint(vocab);
    c.reset('');
    expect(c.tokenAllowed(0)).toBe(true);  // 'module'
    expect(c.tokenAllowed(2)).toBe(false); // 'fn'
    expect(c.canStop).toBe(false);

    c.advance('module');
    c.advance(' patrol');
    expect(c.tokenAllowed(2)).toBe(true); // 'fn' now valid at top level
    expect(c.tokenAllowed(3)).toBe(true); // 'lens'
    expect(c.tokenAllowed(4)).toBe(false); // 'let' is body-only
  });
});
