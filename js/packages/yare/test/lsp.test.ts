// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { describe, expect, it } from 'vitest';
import { YareLanguageService } from '../src/lsp';

describe('Yare Language Server Protocol (LSP)', () => {
  const service = new YareLanguageService();

  const VALID_CODE = `module patrol
lens wisdom    = (thought, emotion, reason, action)
lens technical = (thought, energy, resonance, action)

fn assess(d: duplex<lead: technical>) -> trit {
  return resonate(d, 0.2)
}
`;

  const INVALID_CODE = `module broken
lens wisdom    = (thought, emotion, reason, action)
lens technical = (thought, energy, resonance, action)

fn cross_lens(w: tera<wisdom>) -> tera<technical> {
  return w
}
`;

  it('reports zero diagnostics for valid code', () => {
    const diags = service.getDiagnostics(VALID_CODE);
    expect(diags).toEqual([]);
  });

  it('reports precise diagnostic range and error for lens mixing', () => {
    const diags = service.getDiagnostics(INVALID_CODE);
    expect(diags.length).toBeGreaterThanOrEqual(1);
    expect(diags[0]!.message).toContain('declares -> tera<technical> but returns tera<wisdom>');
    expect(diags[0]!.severity).toBe(1);
    expect(diags[0]!.range.start.line).toBe(4); // 0-indexed line 5
  });

  it('provides rich hover documentation for keywords', () => {
    // Hover on 'duplex' (line 4, character 15)
    const hover = service.getHover(VALID_CODE, { line: 4, character: 15 });
    expect(hover).not.toBeNull();
    expect(hover!.contents.value).toContain('Duplex Type');
    expect(hover!.contents.value).toContain('lead');
    expect(hover!.contents.value).toContain('mirror');
  });

  it('provides visual lens inspection hover for declared lenses', () => {
    // Hover on 'technical' (line 2, character 7)
    const hover = service.getHover(VALID_CODE, { line: 2, character: 7 });
    expect(hover).not.toBeNull();
    expect(hover!.contents.value).toContain('Lens `technical`');
    expect(hover!.contents.value).toContain('thought, energy, resonance, action');
  });

  it('provides completions including keywords, builtins, lenses, and snippets', () => {
    const completions = service.getCompletions(VALID_CODE, { line: 4, character: 0 });
    const labels = completions.map((c) => c.label);

    expect(labels).toContain('duplex');
    expect(labels).toContain('resonate');
    expect(labels).toContain('wisdom');
    expect(labels).toContain('technical');
    expect(labels).toContain('fn-duplex');
  });

  it('locates definitions of declared lenses', () => {
    const uri = 'file:///workspace/patrol.yare';
    // 'technical' used on line 4, character 27
    const def = service.getDefinition(uri, VALID_CODE, { line: 4, character: 27 });
    expect(def).not.toBeNull();
    expect(def!.uri).toBe(uri);
    expect(def!.range.start.line).toBe(2); // declared on line 2 (0-indexed)
  });

  it('extracts outline document symbols', () => {
    const symbols = service.getDocumentSymbols(VALID_CODE);
    const names = symbols.map((s) => s.name);

    expect(names).toContain('patrol');
    expect(names).toContain('wisdom');
    expect(names).toContain('technical');
    expect(names).toContain('assess');
  });
});
