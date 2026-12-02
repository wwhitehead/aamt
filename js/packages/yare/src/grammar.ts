// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * Yare Grammar-Constrained Token Filter & State Machine.
 *
 * Enforces Yare EBNF grammar rules during autoregressive decoding so that
 * models (like BeyondSight-GaIaN) cannot emit tokens violating Yare syntax.
 *
 * ## Grammar Rules (from docs/yare/DESIGN.md & syntax.ts)
 *
 * file       := 'module' qname decl*
 * decl       := lens | record | const | frequency | weights | fn
 * lens       := 'lens' IDENT '=' '(' IDENT ',' IDENT ',' IDENT ',' IDENT ')'
 * record     := 'record' IDENT '{' (IDENT ':' type (',' IDENT ':' type)*)? '}'
 * const      := 'const' IDENT ':' type '=' expr
 * frequency  := 'frequency' IDENT '=' expr
 * weights    := 'weights' IDENT ':' TENSOR_TYPE '[' NUM ',' NUM ']' '=' STRING
 * fn         := ('@tera' '(' IDENT ':' NUM ',' NUM ',' NUM ',' NUM ')')?
 *               'fn' IDENT '(' params? ')' '->' type ('weight' expr 'under' IDENT)? block
 * block      := '{' ( 'let' IDENT (':' type)? '=' expr
 *                    | 'return' expr
 *                    | 'for' IDENT 'in' NUM '..' NUM block
 *                    | postfix '[' expr ']' '=' expr )* '}'
 * type       := IDENT ('<' IDENT '>')?  |  IDENT '<' IDENT ':' IDENT (',' IDENT ':' IDENT)* '>'
 */

export type GrammarState =
  | 'START'               // Expecting 'module'
  | 'MODULE_NAME'         // Expecting module identifier
  | 'TOP_LEVEL'           // Expecting decl ('lens' | 'const' | 'frequency' | 'weights' | 'fn' | EOF)
  | 'LENS_NAME'           // Expecting lens identifier
  | 'LENS_EQUALS'         // Expecting '='
  | 'LENS_LPAREN'         // Expecting '('
  | 'LENS_AXIS_1'         // Expecting axis 1 identifier
  | 'LENS_COMMA_1'        // Expecting ','
  | 'LENS_AXIS_2'         // Expecting axis 2 identifier
  | 'LENS_COMMA_2'        // Expecting ','
  | 'LENS_AXIS_3'         // Expecting axis 3 identifier
  | 'LENS_COMMA_3'        // Expecting ','
  | 'LENS_AXIS_4'         // Expecting axis 4 identifier
  | 'LENS_RPAREN'         // Expecting ')'
  | 'FN_NAME'             // Expecting function identifier
  | 'FN_LPAREN'           // Expecting '('
  | 'FN_PARAMS'           // Expecting param or ')'
  | 'FN_ARROW'            // Expecting '->'
  | 'FN_RET_TYPE'         // Expecting return type
  | 'FN_YOKE_OR_BODY'     // Expecting 'weight' or '{'
  | 'FN_YOKE_WEIGHT'      // Expecting weight expression
  | 'FN_YOKE_UNDER'       // Expecting 'under'
  | 'FN_YOKE_FREQ'        // Expecting frequency identifier
  | 'FN_BODY'             // Inside function body: let | return | '}'
  | 'DONE';

export interface GrammarDecision {
  readonly state: GrammarState;
  readonly expected: readonly string[];
  readonly allowedPunctuation: readonly string[];
  readonly allowIdent: boolean;
  readonly allowNumber: boolean;
  readonly allowString: boolean;
}

export class YareGrammarTracker {
  private state: GrammarState = 'START';
  private depth = 0;

  public getState(): GrammarState {
    return this.state;
  }

  public getDepth(): number {
    return this.depth;
  }

  /** Reset state machine to beginning of module. */
  public reset(): void {
    this.state = 'START';
    this.depth = 0;
  }

  /**
   * Process a single token piece and advance grammar state.
   * Returns true if transition was accepted, false if invalid token for state.
   */
  public advance(token: string): boolean {
    const t = token.trim();
    if (!t) return true; // whitespace is always accepted

    switch (this.state) {
      case 'START':
        if (t === 'module') {
          this.state = 'MODULE_NAME';
          return true;
        }
        return false;

      case 'MODULE_NAME':
        if (/^[a-zA-Z_][a-zA-Z0-9_.]*$/.test(t)) {
          this.state = 'TOP_LEVEL';
          return true;
        }
        return false;

      case 'TOP_LEVEL':
        if (t === 'lens') {
          this.state = 'LENS_NAME';
          return true;
        }
        if (t === 'fn') {
          this.state = 'FN_NAME';
          return true;
        }
        if (t === 'const' || t === 'frequency' || t === 'weights' || t === 'record') {
          // Handled generically
          return true;
        }
        return false;

      case 'LENS_NAME':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'LENS_EQUALS';
          return true;
        }
        return false;

      case 'LENS_EQUALS':
        if (t === '=') {
          this.state = 'LENS_LPAREN';
          return true;
        }
        return false;

      case 'LENS_LPAREN':
        if (t === '(') {
          this.state = 'LENS_AXIS_1';
          return true;
        }
        return false;

      case 'LENS_AXIS_1':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'LENS_COMMA_1';
          return true;
        }
        return false;

      case 'LENS_COMMA_1':
        if (t === ',') {
          this.state = 'LENS_AXIS_2';
          return true;
        }
        return false;

      case 'LENS_AXIS_2':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'LENS_COMMA_2';
          return true;
        }
        return false;

      case 'LENS_COMMA_2':
        if (t === ',') {
          this.state = 'LENS_AXIS_3';
          return true;
        }
        return false;

      case 'LENS_AXIS_3':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'LENS_COMMA_3';
          return true;
        }
        return false;

      case 'LENS_COMMA_3':
        if (t === ',') {
          this.state = 'LENS_AXIS_4';
          return true;
        }
        return false;

      case 'LENS_AXIS_4':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'LENS_RPAREN';
          return true;
        }
        return false;

      case 'LENS_RPAREN':
        if (t === ')') {
          this.state = 'TOP_LEVEL';
          return true;
        }
        return false;

      case 'FN_NAME':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'FN_LPAREN';
          return true;
        }
        return false;

      case 'FN_LPAREN':
        if (t === '(') {
          this.state = 'FN_PARAMS';
          return true;
        }
        return false;

      case 'FN_PARAMS':
        if (t === ')') {
          this.state = 'FN_ARROW';
          return true;
        }
        // Parameters: name: type
        return true;

      case 'FN_ARROW':
        if (t === '->') {
          this.state = 'FN_RET_TYPE';
          return true;
        }
        return false;

      case 'FN_RET_TYPE':
        // Type e.g. trit, tera<technical>, duplex<lead: technical>
        if (t === '{') {
          this.state = 'FN_BODY';
          this.depth++;
          return true;
        }
        if (t === 'weight') {
          this.state = 'FN_YOKE_WEIGHT';
          return true;
        }
        return true;

      case 'FN_YOKE_WEIGHT':
        if (/^\d+$/.test(t)) {
          this.state = 'FN_YOKE_UNDER';
          return true;
        }
        return false;

      case 'FN_YOKE_UNDER':
        if (t === 'under') {
          this.state = 'FN_YOKE_FREQ';
          return true;
        }
        return false;

      case 'FN_YOKE_FREQ':
        if (/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(t)) {
          this.state = 'FN_YOKE_OR_BODY';
          return true;
        }
        return false;

      case 'FN_YOKE_OR_BODY':
        if (t === '{') {
          this.state = 'FN_BODY';
          this.depth++;
          return true;
        }
        return false;

      case 'FN_BODY':
        if (t === '{') {
          this.depth++;
          return true;
        }
        if (t === '}') {
          this.depth--;
          if (this.depth <= 0) {
            this.state = 'TOP_LEVEL';
          }
          return true;
        }
        // Statements inside body
        return true;

      default:
        return true;
    }
  }

  /**
   * Evaluate whether candidate token string is valid as next addition to current text.
   */
  public isTokenValid(token: string): boolean {
    const trimmed = token.trim();
    if (!trimmed) return true; // whitespace always valid

    // Deep copy state to trial transition
    const clone = new YareGrammarTracker();
    clone.state = this.state;
    clone.depth = this.depth;
    return clone.advance(trimmed);
  }
}

/**
 * A stateful grammar constraint for a streaming decoder.
 *
 * `createYareTokenPredicate` is the one-shot form: it fast-forwards a tracker over a fixed text.
 * A generator sees one token at a time, so it needs the other half: advance the tracker by the
 * piece just emitted and let the predicate cache reset. The runtime owns one of these per
 * constrained turn; the vocabulary is the model's own (the kernel never builds it).
 */
const YARE_VOCAB_STATE_CACHE = new WeakMap<readonly string[], Map<string, Uint32Array>>();

export class YareTokenConstraint {
  private readonly tracker = new YareGrammarTracker();
  private readonly cache = new Map<number, boolean>();

  constructor(private readonly vocab: readonly string[]) {}

  reset(text = ''): void {
    this.tracker.reset();
    this.cache.clear();
    this.advance(text);
  }

  /** Advance by one generated piece. A piece may contain several lexical tokens. */
  advance(text: string): void {
    const tokens = text.match(/[a-zA-Z_][a-zA-Z0-9_.]*|[0-9]+|->|[=(),{}:<>]|[^\s]/g) || [];
    for (const tok of tokens) this.tracker.advance(tok);
    this.cache.clear();
  }

  /** True when the grammar has reached the end of a complete module. */
  get canStop(): boolean {
    return this.tracker.getState() === 'DONE';
  }

  /** Canonical state key for 2-bit GPU `TritMask` (`trit2MaskWords`) FST caching. */
  get stateKey(): string {
    const st = this.tracker.getState();
    const depth = st === 'FN_BODY' ? (this.tracker.getDepth() <= 1 ? 1 : 2) : 0;
    return `${st}|${depth}|${this.canStop ? 1 : 0}`;
  }

  /**
   * Populate a packed 2-bit `TritMask` (`16` tokens per `u32`, `0b00 = TRIT2_NEUTRAL_ALLOW`, `0b11 = TRIT2_HARD_FORBID`)
   * matching `sovereign-gpu-grammar-fst.ts` & `argmax.wgsl` for zero-CPU-readback WebGPU argmax/top-k and speculative FST verification.
   */
  fillTrit2Mask(outWords: Uint32Array, stopTokenIds: readonly number[] = []): Uint32Array {
    let byState = YARE_VOCAB_STATE_CACHE.get(this.vocab);
    if (!byState) {
      byState = new Map<string, Uint32Array>();
      YARE_VOCAB_STATE_CACHE.set(this.vocab, byState);
    }
    const key = `${this.stateKey}|${stopTokenIds.join(',')}`;
    let cached = byState.get(key);
    if (!cached) {
      const nWords = Math.ceil(this.vocab.length / 16);
      cached = new Uint32Array(nWords);
      cached.fill(0xffffffff); // Initialize all 2-bit slots to 0b11 (TRIT2_HARD_FORBID = 3)
      const stopSet = stopTokenIds.length > 0 ? new Set<number>(stopTokenIds) : null;
      const stopOk = this.canStop;
      for (let id = 0; id < this.vocab.length; id++) {
        const ok = stopSet?.has(id) ? stopOk : this.tracker.isTokenValid(this.vocab[id]!);
        if (ok) {
          // Clear 2-bit slot to 0b00 (TRIT2_NEUTRAL_ALLOW = 0)
          cached[id >>> 4]! &= ~(0x3 << ((id & 15) << 1));
        }
      }
      byState.set(key, cached);
    }
    outWords.set(cached.subarray(0, outWords.length));
    return outWords;
  }

  tokenAllowed = (tokenId: number): boolean => {
    if (this.cache.has(tokenId)) return this.cache.get(tokenId)!;
    const tokenStr = this.vocab[tokenId];
    if (tokenStr === undefined) return false;
    const allowed = this.tracker.isTokenValid(tokenStr);
    this.cache.set(tokenId, allowed);
    return allowed;
  };
}

/**
 * Creates a fast predicate `(tokenId: number) => boolean` for logit masking
 * given a vocabulary table and current text.
 */
export function createYareTokenPredicate(
  vocab: readonly string[],
  currentText: string,
): (tokenId: number) => boolean {
  const constraint = new YareTokenConstraint(vocab);
  constraint.reset(currentText);
  return constraint.tokenAllowed;
}
