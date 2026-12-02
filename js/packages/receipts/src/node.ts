// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
import { createHash } from 'node:crypto';
import { canonical } from './receipt.js';

/**
 * The identity of any value, synchronously: `sha384:<hex>` over its canonical bytes.
 *
 * The same canonical encoder as `contentId`, so a value hashed here and a value hashed there are
 * the same identity. It exists because a change bus emits synchronously and an `await` between "the
 * change happened" and "the event says so" is a window in which a subscriber can read the old state.
 */
export function contentIdSync(value: unknown): string {
  return `sha384:${createHash('sha384').update(canonical(value)).digest('hex')}`;
}
