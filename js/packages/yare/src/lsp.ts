// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare Language Server Protocol (LSP) Service & Stdio Server.
 *
 * Provides editor intelligence for Yare (.yare) files:
 * 1. Diagnostics (live compile/syntax errors, lens mixing, totality, yoke checks)
 * 2. Hover information (nominal lens axes, Tera4 hypersphere types, builtin docs, duplex geometry)
 * 3. Auto-completion (keywords, builtins, document-defined lenses, code snippets)
 * 4. Document symbols (outline view of modules, lenses, constants, functions)
 * 5. Definition provider (go to definition for lenses and functions)
 *
 * Implements standard JSON-RPC 2.0 over stdio and as a programmatic LanguageService.
 */

import { compile, type Diagnostic as YareDiagnostic } from './compile';
import { lex, parse, type ModuleAst, type Token } from './syntax';
import { BUILTIN, BUILTINS, DUPLEX_FORMS, GRAPHICS_FORMS, OTHER_FORMS } from './builtins';

export interface Position {
  line: number; // 0-indexed in LSP
  character: number; // 0-indexed in LSP
}

export interface Range {
  start: Position;
  end: Position;
}

export interface LspDiagnostic {
  range: Range;
  message: string;
  severity: 1 | 2 | 3 | 4; // 1 = Error, 2 = Warning, 3 = Info, 4 = Hint
  source: 'yare';
}

export interface Hover {
  contents: { kind: 'markdown'; value: string };
  range?: Range;
}

export interface CompletionItem {
  label: string;
  kind: number; // 3: Function, 6: Variable, 7: Class, 14: Keyword, 15: Snippet
  detail?: string;
  documentation?: { kind: 'markdown'; value: string };
  insertText?: string;
  insertTextFormat?: 1 | 2; // 2 = Snippet
}

export interface DocumentSymbol {
  name: string;
  detail?: string;
  kind: number; // 5: Class, 6: Method, 12: Function, 13: Variable, 14: Constant
  range: Range;
  selectionRange: Range;
}

export interface Location {
  uri: string;
  range: Range;
}

// ── Built-in Knowledge Base for Hovers & Docs ───────────────────────────────

const KEYWORD_DOCS: Record<string, { detail: string; doc: string }> = {
  duplex: {
    detail: 'duplex<lead: L, mirror: M>',
    doc: '### Duplex Type\n\nA paired geometric type holding two simultaneous perspectives: **lead** and **mirror** strands. Evaluated simultaneously on the Riemannian manifold without collapsing into scalar averages. Checked via `resonate`.',
  },
  lens: {
    detail: 'lens <name> = (axis0, axis1, axis2, axis3)',
    doc: '### Nominal Lens\n\nDeclares a nominal coordinate frame on the 4D unit hypersphere (`Tera4`). Prevents semantic confusion at compile-time: e.g. `tera<wisdom>` cannot be assigned to `tera<technical>` without explicit geometric projection.',
  },
  tera: {
    detail: 'tera<Lens>',
    doc: '### Tera4 Unit Vector\n\nA 4-dimensional unit vector constrained to the hypersphere $S^3$. Represents continuous psychological, energetic, or physical state.',
  },
  record: {
    detail: 'record <Name> { field: type, … }',
    doc: '### Record\n\nA named, fixed set of **scalar** fields — a block of registers, one per field. `r.field` is a static register read and `r.field = e` binds a fresh register, so there is no store and no addressing mode. An array may hold records: `[Needs; 4]` is a table. A record is a **local** — a parameter or a result is one register, and a record is several.',
  },
  example: {
    detail: 'example fn(args) == value',
    doc: '### Example\n\nA claim the source makes about its own function: `example ease(3.0) == 6.0`. Not a comment — admission **runs** it and compares bit-for-bit, so a module whose examples do not hold is refused before it runs anywhere. Arguments and the claimed value are compile-time constants, so an example needs no host, no clock and no randomness. A proposal form may be the claimed value, since a proposal word is a constant by construction: `example pick(0.9) == act_go_home()`.',
  },
  trit: {
    detail: 'trit (-1, 0, +1)',
    doc: '### Balanced Ternary Primitive\n\n- `+1`: Consensus / Agreement\n- ` 0`: Unresolved / Insufficient evidence\n- `-1`: Active Divergence / Contradiction\n\nOperated on via `trit_and`, `trit_or`, `trit_neg`, `trit_consensus`.',
  },
  resonate: {
    detail: 'resonate(d: duplex, threshold: float) -> trit',
    doc: '### Resonate Opcode\n\nCalculates geodesic overlap (Fisher–Rao arc length) between lead and mirror strands. Returns `+1` if within tolerance, `-1` if divergent.',
  },
  weight: {
    detail: 'weight <W> under <F>',
    doc: '### Ma\'at HeartScale Yoke\n\nEnforces that action weight $W$ under civic frequency $F$ satisfies $W / F \\le 1.0$. An action that cannot state its cost is refused at the gate (WP-02).',
  },
  frequency: {
    detail: 'frequency <name> = <expr>',
    doc: '### Agent Frequency\n\nDeclares the civic resonance frequency of an actor, earned through constructive world deeds.',
  },
  module: {
    detail: 'module <qname>',
    doc: '### Yare Module Declaration\n\nDeclares the namespace of the geometric compilation unit.',
  },
  fn: {
    detail: 'fn <name>(<params>) -> <type> [weight W under F] { <body> }',
    doc: '### Yare Function\n\nA total, acyclic geometric transformation. Recursion is prohibited by construction; all calls are inlined.',
  },
};

// ── Language Service Core ───────────────────────────────────────────────────

export class YareLanguageService {
  private readonly documents = new Map<string, string>();

  public setDocument(uri: string, content: string): void {
    this.documents.set(uri, content);
  }

  public removeDocument(uri: string): void {
    this.documents.delete(uri);
  }

  public getDocument(uri: string): string | undefined {
    return this.documents.get(uri);
  }

  /** Run compilation and return LSP diagnostics. */
  public getDiagnostics(content: string): LspDiagnostic[] {
    const r = compile(content);
    if (r.ok) return [];

    return r.diagnostics.map((d: YareDiagnostic) => {
      const line = Math.max(0, d.line - 1);
      const col = Math.max(0, d.col - 1);
      return {
        range: {
          start: { line, character: col },
          end: { line, character: col + 1 },
        },
        message: d.message,
        severity: 1,
        source: 'yare',
      };
    });
  }

  /** Find hover documentation for token under cursor. */
  public getHover(content: string, pos: Position): Hover | null {
    const tokens = this.safeLex(content);
    const targetLine = pos.line + 1;
    const targetCol = pos.character + 1;

    const token = tokens.find((t) => {
      if (t.span.line !== targetLine) return false;
      const start = t.span.col;
      const end = start + t.text.length;
      return targetCol >= start && targetCol <= end;
    });

    if (!token) return null;

    const name = token.text;

    // 1. Keyword doc
    if (KEYWORD_DOCS[name]) {
      const entry = KEYWORD_DOCS[name]!;
      return {
        contents: {
          kind: 'markdown',
          value: `**${entry.detail}**\n\n${entry.doc}`,
        },
      };
    }

    // 2. Builtin function or compile-time form
    const b = BUILTIN.get(name);
    if (b) {
      return {
        contents: {
          kind: 'markdown',
          value: `### Builtin \`${b.name}\`\n\n**Opcode:** \`0x${b.op.toString(16)}\`\n\n${b.doc || 'Vortex VM native geometric instruction.'}`,
        },
      };
    }
    const df = DUPLEX_FORMS.get(name) || OTHER_FORMS.get(name) || GRAPHICS_FORMS.get(name);
    if (df) {
      return {
        contents: {
          kind: 'markdown',
          value: `### Builtin Form \`${name}\`\n\n${df}`,
        },
      };
    }

    // 3. Document AST Symbols
    const ast = this.safeParse(content);
    if (ast) {
      for (const d of ast.decls) {
        if (d.name === name) {
          if (d.kind === 'lens') {
            return {
              contents: {
                kind: 'markdown',
                value: `### Lens \`${d.name}\`\n\n**Axes:** \`[${d.axes.join(', ')}]\`\n\n**Geometry:** 4-Dimensional Unit Hypersphere ($S^3$ manifold).`,
              },
            };
          }
          if (d.kind === 'fn') {
            const yoke = d.yoke ? `\n\n**Yoke:** \`weight under ${d.yoke.under}\`` : '\n\n**Yoke:** None (Read-only / Unyoked)';
            return {
              contents: {
                kind: 'markdown',
                value: `### Function \`${d.name}\`\n\n\`fn ${d.name}(...) -> ${d.result.name}\`${yoke}`,
              },
            };
          }
          if (d.kind === 'const') {
            return {
              contents: {
                kind: 'markdown',
                value: `### Constant \`${d.name}\`\n\nType: \`${d.type.name}\``,
              },
            };
          }
        }
      }
    }

    return null;
  }

  /** Return autocomplete suggestions at cursor. */
  public getCompletions(content: string, _pos: Position): CompletionItem[] {
    const items: CompletionItem[] = [];

    // Keywords
    const keywords = ['module', 'lens', 'record', 'example', 'fn', 'const', 'frequency', 'weight', 'under', 'let', 'return', 'for', 'in', 'duplex', 'trit', 'tera', 'as'];
    for (const kw of keywords) {
      items.push({
        label: kw,
        kind: 14, // Keyword
        detail: KEYWORD_DOCS[kw]?.detail ?? `keyword ${kw}`,
        documentation: KEYWORD_DOCS[kw] ? { kind: 'markdown', value: KEYWORD_DOCS[kw]!.doc } : undefined,
      });
    }

    // Builtins
    for (const b of BUILTINS) {
      items.push({
        label: b.name,
        kind: 3, // Function
        detail: `builtin ${b.name}`,
        documentation: { kind: 'markdown', value: b.doc || `Opcode: 0x${b.op.toString(16)}` },
      });
    }

    // Duplex and compile-time forms
    for (const [name, doc] of DUPLEX_FORMS) {
      items.push({
        label: name,
        kind: 3,
        detail: `form ${name}`,
        documentation: { kind: 'markdown', value: doc },
      });
    }

    // Declared lenses in AST
    const ast = this.safeParse(content);
    if (ast) {
      for (const d of ast.decls) {
        if (d.kind === 'lens') {
          items.push({
            label: d.name,
            kind: 7, // Class
            detail: `lens ${d.name} = (${d.axes.join(', ')})`,
          });
        }
      }
    }

    // Code Snippets
    items.push({
      label: 'lens-def',
      kind: 15, // Snippet
      detail: 'Define a 4-axis nominal lens',
      insertText: 'lens ${1:wisdom} = (${2:thought}, ${3:emotion}, ${4:reason}, ${5:action})\n',
      insertTextFormat: 2,
    });
    items.push({
      label: 'fn-duplex',
      kind: 15,
      detail: 'Define a duplex resonance function',
      insertText: 'fn ${1:compare}(d: duplex<lead: ${2:technical}>) -> trit weight 1 under ${3:frequency} {\n  return resonate(d, ${4:0.2})\n}\n',
      insertTextFormat: 2,
    });

    return items;
  }

  /** Find definition location of identifier. */
  public getDefinition(uri: string, content: string, pos: Position): Location | null {
    const tokens = this.safeLex(content);
    const targetLine = pos.line + 1;
    const targetCol = pos.character + 1;

    const token = tokens.find((t) => {
      if (t.span.line !== targetLine) return false;
      const start = t.span.col;
      const end = start + t.text.length;
      return targetCol >= start && targetCol <= end;
    });

    if (!token) return null;

    const ast = this.safeParse(content);
    if (!ast) return null;

    for (const d of ast.decls) {
      if (d.name === token.text) {
        const line = Math.max(0, d.span.line - 1);
        const character = Math.max(0, d.span.col - 1);
        return {
          uri,
          range: {
            start: { line, character },
            end: { line, character: character + d.name.length },
          },
        };
      }
    }

    return null;
  }

  /** Extract document symbols for outline. */
  public getDocumentSymbols(content: string): DocumentSymbol[] {
    const ast = this.safeParse(content);
    if (!ast) return [];

    const symbols: DocumentSymbol[] = [];

    // Module symbol
    symbols.push({
      name: ast.name,
      detail: 'module',
      kind: 5, // Class/Namespace
      range: { start: { line: 0, character: 0 }, end: { line: 0, character: ast.name.length + 7 } },
      selectionRange: { start: { line: 0, character: 7 }, end: { line: 0, character: ast.name.length + 7 } },
    });

    for (const d of ast.decls) {
      const line = Math.max(0, d.span.line - 1);
      const character = Math.max(0, d.span.col - 1);
      const endChar = character + d.name.length;

      let kind = 13; // Variable
      let detail = '';

      if (d.kind === 'lens') {
        kind = 5; // Class
        detail = `(${d.axes.join(', ')})`;
      } else if (d.kind === 'fn') {
        kind = 12; // Function
        detail = `-> ${d.result.name}`;
      } else if (d.kind === 'const') {
        kind = 14; // Constant
        detail = d.type.name;
      }

      symbols.push({
        name: d.name,
        detail,
        kind,
        range: { start: { line, character }, end: { line, character: endChar } },
        selectionRange: { start: { line, character }, end: { line, character: endChar } },
      });
    }

    return symbols;
  }

  private safeLex(content: string): Token[] {
    try {
      return lex(content);
    } catch {
      return [];
    }
  }

  private safeParse(content: string): ModuleAst | null {
    try {
      return parse(content);
    } catch {
      return null;
    }
  }
}

// ── JSON-RPC 2.0 Stdio LSP Server ───────────────────────────────────────────

export function startLspServer(): void {
  const service = new YareLanguageService();
  let buffer = '';

  const send = (msg: unknown) => {
    const payload = JSON.stringify(msg);
    const header = `Content-Length: ${Buffer.byteLength(payload, 'utf8')}\r\n\r\n`;
    process.stdout.write(header + payload);
  };

  const handleMessage = (msg: any) => {
    const id = msg.id;
    const method = msg.method;
    const params = msg.params;

    if (method === 'initialize') {
      send({
        jsonrpc: '2.0',
        id,
        result: {
          capabilities: {
            textDocumentSync: 1, // Full sync
            hoverProvider: true,
            completionProvider: {
              triggerCharacters: ['.', '<', '(', ':'],
            },
            definitionProvider: true,
            documentSymbolProvider: true,
          },
          serverInfo: {
            name: 'yare-lsp',
            version: '0.1.0',
          },
        },
      });
      return;
    }

    if (method === 'textDocument/didOpen') {
      const uri = params.textDocument.uri;
      const text = params.textDocument.text;
      service.setDocument(uri, text);
      const diagnostics = service.getDiagnostics(text);
      send({
        jsonrpc: '2.0',
        method: 'textDocument/publishDiagnostics',
        params: { uri, diagnostics },
      });
      return;
    }

    if (method === 'textDocument/didChange') {
      const uri = params.textDocument.uri;
      const text = params.contentChanges[0].text;
      service.setDocument(uri, text);
      const diagnostics = service.getDiagnostics(text);
      send({
        jsonrpc: '2.0',
        method: 'textDocument/publishDiagnostics',
        params: { uri, diagnostics },
      });
      return;
    }

    if (method === 'textDocument/didClose') {
      service.removeDocument(params.textDocument.uri);
      return;
    }

    if (method === 'textDocument/hover') {
      const doc = service.getDocument(params.textDocument.uri) || '';
      const hover = service.getHover(doc, params.position);
      send({ jsonrpc: '2.0', id, result: hover });
      return;
    }

    if (method === 'textDocument/completion') {
      const doc = service.getDocument(params.textDocument.uri) || '';
      const items = service.getCompletions(doc, params.position);
      send({ jsonrpc: '2.0', id, result: items });
      return;
    }

    if (method === 'textDocument/definition') {
      const uri = params.textDocument.uri;
      const doc = service.getDocument(uri) || '';
      const loc = service.getDefinition(uri, doc, params.position);
      send({ jsonrpc: '2.0', id, result: loc });
      return;
    }

    if (method === 'textDocument/documentSymbol') {
      const doc = service.getDocument(params.textDocument.uri) || '';
      const symbols = service.getDocumentSymbols(doc);
      send({ jsonrpc: '2.0', id, result: symbols });
      return;
    }

    if (id !== undefined) {
      send({ jsonrpc: '2.0', id, result: null });
    }
  };

  process.stdin.on('data', (chunk: { toString(encoding: string): string }) => {
    buffer += chunk.toString('utf8');
    while (true) {
      const headerEnd = buffer.indexOf('\r\n\r\n');
      if (headerEnd < 0) break;

      const header = buffer.slice(0, headerEnd);
      const match = /Content-Length:\s*(\d+)/i.exec(header);
      if (!match) {
        buffer = buffer.slice(headerEnd + 4);
        continue;
      }

      const length = parseInt(match[1]!, 10);
      const bodyStart = headerEnd + 4;
      if (buffer.length < bodyStart + length) break;

      const body = buffer.slice(bodyStart, bodyStart + length);
      buffer = buffer.slice(bodyStart + length);

      try {
        const json = JSON.parse(body);
        handleMessage(json);
      } catch (err) {
        console.error('LSP JSON parse error:', err);
      }
    }
  });
}

// No CLI bootstrap here, on purpose. It used to be:
//
//   if (import.meta.url === `file://${process.argv[1]}`) startLspServer();
//
// which is a top-level side effect a bundler cannot prove false, so this entire server shipped inside the
// desktop `app.asar` with nothing calling it. The bin now points at `./lsp-cli`, which nothing imports,
// which leaves this module side-effect free and droppable. See `lsp-cli.ts` for the whole story.
