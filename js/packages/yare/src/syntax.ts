// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare source → syntax tree.
 *
 * ## The grammar (phases 1–2)
 *
 * ```
 * file       := 'module' qname decl*
 * decl       := lens | record | const | frequency | example | fn
 * lens       := 'lens' IDENT '=' '(' IDENT ',' IDENT ',' IDENT ',' IDENT ')'
 * record     := 'record' IDENT '{' (IDENT ':' type (',' IDENT ':' type)*)? '}'
 * example    := 'example' IDENT '(' args? ')' '==' expr
 * const      := 'const' IDENT ':' type '=' expr
 * frequency  := 'frequency' IDENT '=' expr
 * fn         := ('@tera' '(' IDENT ':' NUM ',' NUM ',' NUM ',' NUM ')')?
 *               'fn' IDENT '(' params? ')' '->' type ('weight' expr 'under' IDENT)? block
 * block      := '{' ( 'let' IDENT (':' type)? '=' expr
 *                    | 'return' expr
 *                    | 'for' IDENT 'in' NUM '..' NUM block
 *                    | postfix '[' expr ']' '=' expr
 *                    | postfix '.' IDENT '=' expr )* '}'
 * type       := IDENT ('<' IDENT '>')?  |  IDENT '<' IDENT ':' IDENT (',' IDENT ':' IDENT)* '>'
 *             |  '[' type ';' NUM ']'
 * expr       := sum ;  sum := product (('+'|'-') product)* ;  product := unary (('*'|'/') unary)*
 * unary      := '-' unary | postfix ;  postfix := primary ('as' IDENT | '.' IDENT | '[' expr ']')*
 * primary    := NUM | IDENT | IDENT '(' args? ')' | IDENT '{' (IDENT ':' expr (',' …)*)? '}'
 *             | IDENT '.' IDENT '(' args? ')'   // a call into a library module
 *             | '(' expr ')' | '[' expr (',' expr)* ']' | '[' expr ';' expr ']'
 * ```
 *
 * Newlines are not significant and `;` is optional. Comments are `//` and `/* *\/`.
 * Phase 2 added named type arguments (`duplex<lead: technical>`) and member
 * access (`d.forward`, `d.mirror`). Phase 3 adds `step`, `time`, `oscillate` and
 * `phase` (Yare design §12). Bounded loops and fixed-size arrays add `for … in a..b`,
 * `[T; N]`, array literals, `a[i]` and `a[i] = e`; a loop unrolls, so `i` is a constant.
 * Records add `record Name { f: T, … }`, the literal `Name { f: e, … }`, `r.f` and
 * `r.f = e`, and an array may hold records (`[Needs; 4]` is a table). A cross-module call
 * adds `module.fn(args)`, resolved against the modules passed in `compile()`'s `library`
 * option and inlined.
 */

export interface Span {
  readonly line: number;
  readonly col: number;
}

/** Deepest parenthesis or unary nesting the parser accepts (a stack-safety bound for hostile source). */
export const MAX_NESTING = 128;
/** Tallest expression tree accepted: the checker walks it recursively. */
export const MAX_EXPR_HEIGHT = 512;

export class YareSyntaxError extends Error {
  constructor(
    readonly span: Span,
    message: string,
  ) {
    super(`${span.line}:${span.col}: ${message}`);
    this.name = 'YareSyntaxError';
  }
}

// ── Tokens ──────────────────────────────────────────────────────────────────

export type TokenKind = 'ident' | 'number' | 'string' | 'punct' | 'annotation' | 'eof';

export interface Token {
  readonly kind: TokenKind;
  readonly text: string;
  readonly span: Span;
}

const PUNCT = ['->', '==', '..', '(', ')', '{', '}', '[', ']', '<', '>', ',', ':', '=', '+', '-', '*', '/', '.', ';'];

export function lex(source: string): Token[] {
  const out: Token[] = [];
  let i = 0;
  let line = 1;
  let col = 1;
  const advance = (n: number): void => {
    for (let k = 0; k < n; k++) {
      if (source[i] === '\n') {
        line++;
        col = 1;
      } else col++;
      i++;
    }
  };
  while (i < source.length) {
    const c = source[i]!;
    if (c === ' ' || c === '\t' || c === '\r' || c === '\n') {
      advance(1);
      continue;
    }
    if (source.startsWith('//', i)) {
      while (i < source.length && source[i] !== '\n') advance(1);
      continue;
    }
    if (source.startsWith('/*', i)) {
      const start = { line, col };
      const end = source.indexOf('*/', i + 2);
      if (end < 0) throw new YareSyntaxError(start, 'unterminated block comment.');
      advance(end + 2 - i);
      continue;
    }
    const span = { line, col };
    const ident = /^[A-Za-z_][A-Za-z0-9_]*/.exec(source.slice(i));
    if (ident) {
      out.push({ kind: 'ident', text: ident[0], span });
      advance(ident[0].length);
      continue;
    }
    // A number never swallows the `.` of a `..` range: `0..4` is 0, `..`, 4 — not `0.` and `.4`.
    const num = /^(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?/.exec(source.slice(i));
    if (num) {
      out.push({ kind: 'number', text: num[0], span });
      advance(num[0].length);
      continue;
    }
    if (c === '"') {
      // Strings exist only to name a model tensor: no escapes, and a character set that
      // could never mean anything to generated code (tensor names never reach it anyway).
      const m = /^"([A-Za-z0-9_.:/-]{1,256})"/.exec(source.slice(i));
      if (!m)
        throw new YareSyntaxError(
          span,
          'a string is a tensor name: 1–256 of A–Z a–z 0–9 _ . : / -, in double quotes.',
        );
      out.push({ kind: 'string', text: m[1]!, span });
      advance(m[0].length);
      continue;
    }
    if (c === '@') {
      const name = /^@[A-Za-z_][A-Za-z0-9_]*/.exec(source.slice(i));
      if (!name) throw new YareSyntaxError(span, "'@' must start an annotation such as @tera.");
      out.push({ kind: 'annotation', text: name[0], span });
      advance(name[0].length);
      continue;
    }
    const p = PUNCT.find((q) => source.startsWith(q, i));
    if (!p) throw new YareSyntaxError(span, `unexpected character '${c}'.`);
    out.push({ kind: 'punct', text: p, span });
    advance(p.length);
  }
  out.push({ kind: 'eof', text: '', span: { line, col } });
  return out;
}

// ── Tree ────────────────────────────────────────────────────────────────────

export interface TypeRef {
  readonly name: string;
  /** A positional argument: `tera<wisdom>`. */
  readonly arg?: string;
  /** Named arguments: `duplex<lead: technical, mirror: wisdom>`. */
  readonly named?: Readonly<Record<string, string>>;
  /** An array type's element type (`[f32; 4]`). */
  readonly element?: TypeRef;
  /** An array type's length. */
  readonly len?: number;
  readonly span: Span;
}

export type Expr =
  | { readonly kind: 'num'; readonly value: number; readonly span: Span; /** Written with a '.' or an exponent (`1.0`, `2e3`), as opposed to an integer literal (`1`). */ readonly float?: boolean }
  | { readonly kind: 'ref'; readonly name: string; readonly span: Span }
  | { readonly kind: 'call'; readonly callee: string; readonly args: readonly Expr[]; readonly span: Span }
  | { readonly kind: 'neg'; readonly operand: Expr; readonly span: Span }
  | {
      readonly kind: 'bin';
      readonly op: '+' | '-' | '*' | '/';
      readonly left: Expr;
      readonly right: Expr;
      readonly span: Span;
    }
  | { readonly kind: 'as'; readonly operand: Expr; readonly lens: string; readonly span: Span }
  | { readonly kind: 'member'; readonly operand: Expr; readonly field: string; readonly span: Span }
  /** `a[i]` — an array element. The index must be a compile-time constant (see `compile.ts`). */
  | { readonly kind: 'index'; readonly operand: Expr; readonly index: Expr; readonly span: Span }
  /** `[a, b, c]` — an array literal. */
  | { readonly kind: 'arraylit'; readonly items: readonly Expr[]; readonly span: Span }
  /** `[x; N]` — an array filled with one value, N a compile-time constant. */
  | { readonly kind: 'arraysplat'; readonly value: Expr; readonly count: Expr; readonly span: Span }
  /**
   * `Needs { hunger: e, thirst: e }` — a record literal. Every field exactly once, in any order.
   *
   * The name is nominal: it must be a `record` this module declares, so the fields (and their types)
   * are known here rather than inferred from the values.
   */
  | {
      readonly kind: 'recordlit';
      readonly name: string;
      readonly fields: readonly { readonly name: string; readonly value: Expr; readonly span: Span }[];
      readonly span: Span;
    };

export type Stmt =
  | {
      readonly kind: 'let';
      readonly name: string;
      readonly type?: TypeRef;
      readonly value: Expr;
      readonly span: Span;
    }
  | { readonly kind: 'return'; readonly value: Expr; readonly span: Span }
  /** `a[i] = e` — element assignment. `i` must be a compile-time constant. */
  | { readonly kind: 'assign'; readonly target: Expr; readonly value: Expr; readonly span: Span }
  /** `for i in 0..N { … }` — a bounded loop the compiler unrolls. N must be a literal. */
  | {
      readonly kind: 'for';
      readonly name: string;
      readonly from: number;
      readonly to: number;
      readonly body: readonly Stmt[];
      readonly span: Span;
    };

export interface Param {
  readonly name: string;
  readonly type: TypeRef;
  readonly span: Span;
}

export type Decl =
  | {
      readonly kind: 'lens';
      readonly name: string;
      readonly axes: readonly [string, string, string, string];
      readonly span: Span;
    }
  | {
      readonly kind: 'const';
      readonly name: string;
      readonly type: TypeRef;
      readonly value: Expr;
      readonly span: Span;
    }
  | { readonly kind: 'frequency'; readonly name: string; readonly value: Expr; readonly span: Span }
  /**
   * `example ease(3.0) == 6.0` — a claim the author makes about their own function, in the source.
   *
   * Not a comment: admission **runs** it. The arguments and the expected value are compile-time
   * constants, so an example needs no host, no clock and no randomness, and a module whose examples do
   * not hold is refused before it runs anywhere. A claim nobody can check is the thing this replaces.
   */
  | {
      readonly kind: 'example';
      readonly name: string;
      readonly args: readonly Expr[];
      readonly expected: Expr;
      readonly span: Span;
    }
  /**
   * `record Needs { hunger: f32, thirst: f32 }` — a named, fixed set of scalar fields.
   *
   * A declaration rather than an anonymous shape, so a reader can see what a citizen's state *is*, and
   * so the checker has a name to refuse a field against. Fields are scalars: a field is a register.
   */
  | {
      readonly kind: 'record';
      readonly name: string;
      readonly fields: readonly { readonly name: string; readonly type: TypeRef; readonly span: Span }[];
      readonly span: Span;
    }
  /** `weights head: int4[4, 8] = "model.head"` — a frozen model tensor this module reads (class 0x9). */
  | {
      readonly kind: 'weights';
      readonly name: string;
      readonly tensorKind: string;
      readonly rows: number;
      readonly cols: number;
      readonly tensor: string;
      readonly span: Span;
    }
  | {
      readonly kind: 'fn';
      readonly name: string;
      readonly params: readonly Param[];
      readonly result: TypeRef;
      readonly body: readonly Stmt[];
      readonly tera?: {
        readonly lens: string;
        readonly v: readonly [number, number, number, number];
        readonly span: Span;
      };
      readonly yoke?: { readonly weight: Expr; readonly under: string; readonly span: Span };
      /**
       * The context fields this function reads, in the order its `ctx(…)` clause names them.
       *
       * Declared rather than ambient, so a reader — and the journal — can see from the signature that
       * the function depends on the hour or the weather. Each becomes a parameter the host fills.
       */
      readonly context?: readonly string[];
      readonly span: Span;
    };

export interface ModuleAst {
  readonly name: string;
  readonly decls: readonly Decl[];
}

// ── Parser ──────────────────────────────────────────────────────────────────

export function parse(source: string): ModuleAst {
  const toks = lex(source);
  let p = 0;
  const peek = (o = 0): Token => toks[Math.min(p + o, toks.length - 1)]!;
  const next = (): Token => toks[p++]!;
  const isPunct = (t: string): boolean => peek().kind === 'punct' && peek().text === t;
  const isWord = (w: string): boolean => peek().kind === 'ident' && peek().text === w;
  const describe = (t: Token): string => (t.kind === 'eof' ? 'end of file' : `'${t.text}'`);
  const expectPunct = (t: string): Token => {
    if (!isPunct(t)) throw new YareSyntaxError(peek().span, `expected '${t}', found ${describe(peek())}.`);
    return next();
  };
  const expectWord = (w: string): Token => {
    if (!isWord(w)) throw new YareSyntaxError(peek().span, `expected '${w}', found ${describe(peek())}.`);
    return next();
  };
  const ident = (what: string): Token => {
    if (peek().kind !== 'ident')
      throw new YareSyntaxError(peek().span, `expected ${what}, found ${describe(peek())}.`);
    return next();
  };
  const number = (): number => {
    const neg = isPunct('-');
    if (neg) next();
    const t = peek();
    if (t.kind !== 'number') throw new YareSyntaxError(t.span, `expected a number, found ${describe(t)}.`);
    next();
    return neg ? -Number(t.text) : Number(t.text);
  };
  const skipSemis = (): void => {
    while (isPunct(';')) next();
  };

  const typeRef = (): TypeRef => {
    if (isPunct('[')) {
      const at = next().span;
      const element = typeRef();
      expectPunct(';');
      const len = number();
      expectPunct(']');
      if (!Number.isInteger(len) || len < 1)
        throw new YareSyntaxError(at, 'an array length is a whole number of elements, at least 1.');
      return { name: 'array', element, len, span: at };
    }
    const name = ident('a type');
    if (isPunct('<')) {
      next();
      const first = ident('a lens name');
      if (!isPunct(':')) {
        expectPunct('>');
        return { name: name.text, arg: first.text, span: name.span };
      }
      const named: Record<string, string> = {};
      let key = first;
      for (;;) {
        expectPunct(':');
        if (named[key.text] !== undefined)
          throw new YareSyntaxError(key.span, `'${key.text}' is given twice.`);
        named[key.text] = ident('a lens name').text;
        if (!isPunct(',')) break;
        next();
        key = ident('a type argument name');
      }
      expectPunct('>');
      return { name: name.text, named, span: name.span };
    }
    return { name: name.text, span: name.span };
  };

  const primary = (): Expr => {
    const t = peek();
    if (t.kind === 'number') {
      next();
      return { kind: 'num', value: Number(t.text), span: t.span, ...(/[.eE]/.test(t.text) ? { float: true } : {}) };
    }
    if (isPunct('[')) {
      const at = next().span;
      const first = expr();
      if (isPunct(';')) {
        next();
        const count = expr();
        expectPunct(']');
        return sized({ kind: 'arraysplat', value: first, count, span: at }, first, count);
      }
      const items: Expr[] = [first];
      while (isPunct(',')) {
        next();
        items.push(expr());
      }
      expectPunct(']');
      return sized({ kind: 'arraylit', items, span: at }, ...items);
    }
    if (isPunct('(')) {
      next();
      const e = expr();
      expectPunct(')');
      return e;
    }
    if (t.kind === 'ident') {
      next();
      // A qualified call: `calm.ease(a)` — a function in another module of the library this module was
      // compiled against. Only when a `(` closes the path, so `r.field` is still a member read.
      if (isPunct('.')) {
        const parts = [t.text];
        let k = 0;
        while (peek(k).kind === 'punct' && peek(k).text === '.' && peek(k + 1).kind === 'ident') {
          parts.push(peek(k + 1).text);
          k += 2;
        }
        if (k > 0 && peek(k).kind === 'punct' && peek(k).text === '(' && parts.length === 2) {
          for (let j = 0; j < k; j++) next();
          next();
          const args: Expr[] = [];
          if (!isPunct(')')) {
            do {
              args.push(expr());
            } while (isPunct(',') && next());
          }
          expectPunct(')');
          return sized({ kind: 'call', callee: `${parts[0]}.${parts[1]}`, args, span: t.span }, ...args);
        }
      }
      if (isPunct('(')) {
        next();
        const args: Expr[] = [];
        if (!isPunct(')')) {
          do {
            args.push(expr());
          } while (isPunct(',') && next());
        }
        expectPunct(')');
        return sized({ kind: 'call', callee: t.text, args, span: t.span }, ...args);
      }
      // `Needs { hunger: e, … }` — a record literal. A `{` can never follow an identifier in any other
      // expression position, so this is unambiguous without lookahead.
      if (isPunct('{')) {
        next();
        const fields: { name: string; value: Expr; span: Span }[] = [];
        if (!isPunct('}')) {
          do {
            const f = ident('a field name');
            expectPunct(':');
            fields.push({ name: f.text, value: expr(), span: f.span });
          } while (isPunct(',') && next());
        }
        expectPunct('}');
        return sized(
          { kind: 'recordlit', name: t.text, fields, span: t.span },
          ...fields.map((f) => f.value),
        );
      }
      return { kind: 'ref', name: t.text, span: t.span };
    }
    throw new YareSyntaxError(t.span, `expected an expression, found ${describe(t)}.`);
  };
  const postfix = (): Expr => {
    let e = primary();
    for (;;) {
      if (isWord('as')) {
        const at = next().span;
        e = sized({ kind: 'as', operand: e, lens: ident('a lens name after as').text, span: at }, e);
      } else if (isPunct('.')) {
        const at = next().span;
        e = sized({ kind: 'member', operand: e, field: ident('a field name after .').text, span: at }, e);
        // A call on a dotted path is a cross-module call, and it names exactly one module and one
        // function: `calm.ease(a)`. Anything else here is a member chain nobody can call.
        if (isPunct('(')) throw new YareSyntaxError(at, 'a cross-module call names one module and one function: module.fn(…).');
      } else if (isPunct('[')) {
        const at = next().span;
        const index = expr();
        expectPunct(']');
        e = sized({ kind: 'index', operand: e, index, span: at }, e, index);
      } else return e;
    }
  };
  /**
   * Hostile-input guards. A recursive-descent parser and a recursive checker can
   * each be driven into a stack overflow by deep nesting (`((((…))))`) or by a long
   * operator chain, which builds a tree as deep as the chain. Source may come from
   * a model (design §9), so both are bounded and refused as syntax errors rather
   * than crashing the host.
   */
  let depth = 0;
  const enter = (span: Span): void => {
    if (++depth > MAX_NESTING)
      throw new YareSyntaxError(span, `expression nested deeper than ${MAX_NESTING} levels.`);
  };
  const height = new WeakMap<Expr, number>();
  const sized = <E extends Expr>(e: E, ...children: Expr[]): E => {
    const h = 1 + children.reduce((m, c) => Math.max(m, height.get(c) ?? 1), 0);
    if (h > MAX_EXPR_HEIGHT)
      throw new YareSyntaxError(e.span, `expression is more than ${MAX_EXPR_HEIGHT} operations deep.`);
    height.set(e, h);
    return e;
  };

  const unary = (): Expr => {
    enter(peek().span);
    try {
      if (isPunct('-')) {
        const at = next().span;
        const operand = unary();
        return sized({ kind: 'neg', operand, span: at }, operand);
      }
      return postfix();
    } finally {
      depth--;
    }
  };
  const product = (): Expr => {
    let e = unary();
    while (isPunct('*') || isPunct('/')) {
      const op = next();
      const right = unary();
      e = sized({ kind: 'bin', op: op.text as '*' | '/', left: e, right, span: op.span }, e, right);
    }
    return e;
  };
  const expr = (): Expr => {
    enter(peek().span);
    try {
      let e = product();
      while (isPunct('+') || isPunct('-')) {
        const op = next();
        const right = product();
        e = sized({ kind: 'bin', op: op.text as '+' | '-', left: e, right, span: op.span }, e, right);
      }
      return e;
    } finally {
      depth--;
    }
  };

  const block = (): Stmt[] => {
    expectPunct('{');
    const body: Stmt[] = [];
    skipSemis();
    while (!isPunct('}')) {
      if (isWord('let')) {
        const at = next().span;
        const name = ident('a name after let').text;
        let type: TypeRef | undefined;
        if (isPunct(':')) {
          next();
          type = typeRef();
        }
        expectPunct('=');
        body.push({ kind: 'let', name, ...(type ? { type } : {}), value: expr(), span: at });
      } else if (isWord('return')) {
        const at = next().span;
        body.push({ kind: 'return', value: expr(), span: at });
      } else if (isWord('for')) {
        const at = next().span;
        const name = ident('a loop variable after for').text;
        expectWord('in');
        const from = number();
        expectPunct('..');
        const to = number();
        body.push({ kind: 'for', name, from, to, body: block(), span: at });
      } else {
        const at = peek().span;
        const target = expr();
        if (!isPunct('='))
          throw new YareSyntaxError(
            at,
            `expected 'let', 'return', 'for' or an assignment, found ${describe(peek())}.`,
          );
        next();
        body.push({ kind: 'assign', target, value: expr(), span: at });
      }
      skipSemis();
    }
    expectPunct('}');
    return body;
  };

  skipSemis();
  expectWord('module');
  let name = ident('a module name').text;
  while (isPunct('.')) {
    next();
    name += `.${ident('a module name segment').text}`;
  }
  skipSemis();

  const decls: Decl[] = [];
  while (peek().kind !== 'eof') {
    const t = peek();
    if (isWord('lens')) {
      next();
      const n = ident('a lens name').text;
      expectPunct('=');
      expectPunct('(');
      const axes = [ident('an axis name').text];
      for (let k = 0; k < 3; k++) {
        expectPunct(',');
        axes.push(ident('an axis name').text);
      }
      if (isPunct(',')) throw new YareSyntaxError(peek().span, 'a lens names exactly four axes.');
      expectPunct(')');
      decls.push({ kind: 'lens', name: n, axes: axes as [string, string, string, string], span: t.span });
    } else if (isWord('example')) {
      next();
      const n = ident('a function name after example').text;
      expectPunct('(');
      const args: Expr[] = [];
      if (!isPunct(')')) {
        do {
          args.push(expr());
        } while (isPunct(',') && next());
      }
      expectPunct(')');
      expectPunct('==');
      decls.push({ kind: 'example', name: n, args, expected: expr(), span: t.span });
    } else if (isWord('record')) {
      next();
      const n = ident('a record name').text;
      expectPunct('{');
      const fields: { name: string; type: TypeRef; span: Span }[] = [];
      if (!isPunct('}')) {
        do {
          const f = ident('a field name');
          expectPunct(':');
          fields.push({ name: f.text, type: typeRef(), span: f.span });
        } while (isPunct(',') && next());
      }
      expectPunct('}');
      decls.push({ kind: 'record', name: n, fields, span: t.span });
    } else if (isWord('const')) {
      next();
      const n = ident('a constant name').text;
      expectPunct(':');
      const type = typeRef();
      expectPunct('=');
      decls.push({ kind: 'const', name: n, type, value: expr(), span: t.span });
    } else if (isWord('weights')) {
      next();
      const n = ident('a weights name').text;
      expectPunct(':');
      // `1bit` lexes as the number 1 then the word `bit`; written together, they are one kind.
      const one = peek();
      const joined = one.kind === 'number' && one.text === '1' && peek(1).kind === 'ident' && peek(1).text === 'bit' && peek(1).span.line === one.span.line && peek(1).span.col === one.span.col + 1;
      if (joined) {
        next();
        next();
      }
      const tensorKind = joined ? '1bit' : ident('a tensor kind (int4, ternary, 1bit or f32)').text;
      expectPunct('[');
      const rows = number();
      expectPunct(',');
      const cols = number();
      expectPunct(']');
      expectPunct('=');
      const s = peek();
      if (s.kind !== 'string')
        throw new YareSyntaxError(s.span, `expected a tensor name in double quotes, found ${describe(s)}.`);
      next();
      decls.push({ kind: 'weights', name: n, tensorKind, rows, cols, tensor: s.text, span: t.span });
    } else if (isWord('frequency')) {
      next();
      const n = ident('a frequency name').text;
      expectPunct('=');
      decls.push({ kind: 'frequency', name: n, value: expr(), span: t.span });
    } else if (t.kind === 'annotation' || isWord('fn')) {
      let tera: Extract<Decl, { kind: 'fn' }>['tera'];
      if (t.kind === 'annotation') {
        if (t.text !== '@tera')
          throw new YareSyntaxError(t.span, `unknown annotation ${t.text}; phase 1 knows @tera.`);
        next();
        expectPunct('(');
        const lens = ident('a lens name').text;
        expectPunct(':');
        const v = [number()];
        for (let k = 0; k < 3; k++) {
          expectPunct(',');
          v.push(number());
        }
        expectPunct(')');
        tera = { lens, v: v as [number, number, number, number], span: t.span };
      }
      const at = expectWord('fn').span;
      const n = ident('a function name').text;
      expectPunct('(');
      const params: Param[] = [];
      if (!isPunct(')')) {
        do {
          const pn = ident('a parameter name');
          expectPunct(':');
          params.push({ name: pn.text, type: typeRef(), span: pn.span });
        } while (isPunct(',') && next());
      }
      expectPunct(')');
      expectPunct('->');
      const result = typeRef();
      // `ctx(hour, weather)` — the read-only context this function reads, declared where a reader can
      // see it. Each field becomes a parameter the host fills, in this order.
      let context: string[] | undefined;
      if (isWord('ctx')) {
        next();
        expectPunct('(');
        context = [ident('a context field name').text];
        while (isPunct(',')) {
          next();
          context.push(ident('a context field name').text);
        }
        expectPunct(')');
      }
      let yoke: Extract<Decl, { kind: 'fn' }>['yoke'];
      if (isWord('weight')) {
        const ys = next().span;
        const weight = expr();
        expectWord('under');
        yoke = { weight, under: ident('a frequency name after under').text, span: ys };
      }
      decls.push({
        kind: 'fn',
        name: n,
        params,
        result,
        body: block(),
        ...(tera ? { tera } : {}),
        ...(yoke ? { yoke } : {}),
        ...(context ? { context } : {}),
        span: tera?.span ?? at,
      });
    } else {
      throw new YareSyntaxError(
        t.span,
        `expected a declaration (lens, const, frequency, weights, fn), found ${describe(t)}.`,
      );
    }
    skipSemis();
  }
  return { name, decls };
}
