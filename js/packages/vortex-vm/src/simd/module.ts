// Copyright © 2026 Weslyn Cory Whitehead Jr. / AsAManThinks Research.
// Licensed under the AAMT Community License 1.0 (LICENSE.md); patents pending, see PATENTS.md.
/**
 * The compiled SIMD datapath, embedded as base64.
 *
 * GENERATED FILE — do not edit. Run `pnpm --filter @aamt/vortex-vm gen:simd`
 * after changing `kernel.c`.
 *
 * 1854 bytes, 15 exports, **one import: `env.memory`**.
 *
 * That single import is the design. A module which *defines* its memory owns a
 * buffer no other thread can name, so it could never be shared; importing it lets
 * the host supply a `SharedArrayBuffer`-backed `WebAssembly.Memory` and hand the
 * same register file to a worker pool. It is also the only import, so there is
 * nothing else to stub at any of the instantiation sites this package runs from.
 *
 * Exported functions: axis_stride, broadcast_axis, footprint, fr_sq_batch, geodesic_batch, meji_batch, off_b0, off_b3, off_kappa, off_out, off_theta0, off_theta3, off_v0, off_v3, ri_batch
 */

const BASE64 =
  'AGFzbQEAAAABNgVgAX8Bf2AHf39/f39/fwBgC39/f39/f39/f39/AGAPf39/f39/f39/f39/f398AGADf398AAIRAQNlbnYG' +
  'bWVtb3J5AgMQgAgDEA8AAAAAAAAAAAAAAgMBAQQEBQFwAQEBBgcBfwFBgCgLB+UBEQ9fX3N0YWNrX3BvaW50ZXIDAAtheGlz' +
  'X3N0cmlkZQAACm9mZl90aGV0YTAAAQpvZmZfdGhldGEzAAIGb2ZmX3YwAAMGb2ZmX3YzAAQJb2ZmX2thcHBhAAUHb2ZmX291' +
  'dAAGBm9mZl9iMAAHBm9mZl9iMwAICWZvb3RwcmludAAJC2ZyX3NxX2JhdGNoAAoOZ2VvZGVzaWNfYmF0Y2gACwhyaV9iYXRj' +
  'aAAMCm1lamlfYmF0Y2gADQ5icm9hZGNhc3RfYXhpcwAOGV9faW5kaXJlY3RfZnVuY3Rpb25fdGFibGUBAAreCw8HACAAQQN0' +
  'CwQAQQALBwAgAEEYbAsHACAAQQV0CwcAIABBOGwLBwAgAEEGdAsIACAAQcgAbAsIACAAQdAAbAsIACAAQegAbAsIACAAQfAA' +
  'bAvpAQIBewF/IAoEQCAIIAlBA3QiCWohDCAHIAlqIQcgAyAJaiEDIAYgCWohBiACIAlqIQIgBSAJaiEFIAEgCWohASAEIAlq' +
  'IQQgACAJaiEJQQAhCANAIAwgCEEDdCIAaiAAIAlq/QAAACAAIARq/QAAAP3xASILIAv98gEgACABav0AAAAgACAFav0AAAD9' +
  '8QEiCyAL/fIB/fABIAAgAmr9AAAAIAAgBmr9AAAA/fEBIgsgC/3yAf3wASAAIANq/QAAACAAIAdq/QAAAP3xASILIAv98gH9' +
  '8AH9CwAAIAhBAmoiCCAKSQ0ACwsLqgICAnsCfyANBEAgDv0UIRAgByAMQQN0IgxqIQcgAyAMaiEDIAsgDGohESAGIAxqIQYg' +
  'AiAMaiECIAogDGohCiAFIAxqIQUgASAMaiEBIAkgDGohCSAEIAxqIQQgACAMaiESIAggDGohCEEAIQsDQCAIIAtBA3QiAGog' +
  'ACASav0AAAAiDyAQIAAgBGr9AAAAIA/98QH98gH98AH9CwAAIAAgCWogACABav0AAAAiDyAQIAAgBWr9AAAAIA/98QH98gH9' +
  '8AH9CwAAIAAgCmogACACav0AAAAiDyAQIAAgBmr9AAAAIA/98QH98gH98AH9CwAAIAAgEWogACADav0AAAAiDyAQIAAgB2r9' +
  'AAAAIA/98QH98gH98AH9CwAAIAtBAmoiCyANSQ0ACwsLpQMCAXsBfyAGBEAgBCAFQQN0IgVqIQggAyAFaiEDIAIgBWohAiAB' +
  'IAVqIQEgACAFaiEFQQAhBANAIAggBEEDdCIAaiAAIAVq/QAAACIHIAf98AH9DAAAAAAAAPC/AAAAAAAA8L/98AH97AH9DAAA' +
  'AAAAAPA/AAAAAAAA8D/98AH9DAAAAAAAAOA/AAAAAAAA4D/98gEgACABav0AAAAiByAH/fAB/QwAAAAAAADwvwAAAAAAAPC/' +
  '/fAB/ewB/QwAAAAAAADwPwAAAAAAAPA//fAB/QwAAAAAAADgPwAAAAAAAOA//fIB/fIBIAAgAmr9AAAAIgcgB/3wAf0MAAAA' +
  'AAAA8L8AAAAAAADwv/3wAf3sAf0MAAAAAAAA8D8AAAAAAADwP/3wAf0MAAAAAAAA4D8AAAAAAADgP/3yAf3yASAAIANq/QAA' +
  'ACIHIAf98AH9DAAAAAAAAPC/AAAAAAAA8L/98AH97AH9DAAAAAAAAPA/AAAAAAAA8D/98AH9DAAAAAAAAOA/AAAAAAAA4D/9' +
  '8gH98gH9CwAAIARBAmoiBCAGSQ0ACwsLqgIBBn8gBgRAIAZBAWshByAEIAVBAnRqIQggAyAFQQN0IgRqIQMgAiAEaiECIAEg' +
  'BGohASAAIARqIQRBACEFA0AgCCAFQQJ0aiIJIAEgBUEDdCIAav0AAAD9DAAAAAAAAOA/AAAAAAAA4D/9TP3EASIKQQJ0QQRx' +
  'IAAgBGr9AAAA/QwAAAAAAADgPwAAAAAAAOA//Uz9xAEiC0EDdEEIcXIgACACav0AAAD9DAAAAAAAAOA/AAAAAAAA4D/9TP3E' +
  'ASIMQQF0QQJxciAAIANq/QAAAP0MAAAAAAAA4D8AAAAAAADgP/1M/cQBIgBBAXFyNgIAIAUgB0kEQCAJIAxBAnEgCkEBdEEE' +
  'cSALQQJ0QQhxcnIgAEEBdnI2AgQLIAVBAmoiBSAGSQ0ACwsLoAECBX8BewJAIAFFDQAgAv0UIQggAUEBa0EBdkEBaiIEQQNx' +
  'IQUgAUEHTwRAIARBfHEhB0EAIQQDQCAAIANBA3RqIgEgCP0LADAgASAI/QsAICABIAj9CwAQIAEgCP0LAAAgA0EIaiEDIARB' +
  'BGoiBCAHRw0ACyAFRQ0BCwNAIAAgA0EDdGogCP0LAAAgA0ECaiEDIAZBAWoiBiAFRw0ACwsL';

const BIN = Uint8Array.from(atob(BASE64), (c) => c.charCodeAt(0));

/** Exports this build provides, for the loader to check rather than assume. */
export const EXPORTS: readonly string[] = ["axis_stride","broadcast_axis","footprint","fr_sq_batch","geodesic_batch","meji_batch","off_b0","off_b3","off_kappa","off_out","off_theta0","off_theta3","off_v0","off_v3","ri_batch"];

/** Compiled size in bytes. Small enough that inlining costs nothing measurable. */
export const BYTE_LENGTH = 1854;

/**
 * Instantiate the datapath.
 *
 * Synchronous on purpose: `WebAssembly.Module` from a `Uint8Array` is compiled
 * synchronously for buffers under 4 KB, so there is no `compile` promise to
 * await and no way for a caller to forget to.
 */
export const instantiate = (memory: WebAssembly.Memory): WebAssembly.Instance => {
  const module = new WebAssembly.Module(BIN);
  return new WebAssembly.Instance(module, { env: { memory } });
};
