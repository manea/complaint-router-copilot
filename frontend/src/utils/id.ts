const SAFE_CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/** Generate a short collision-resistant ID such as P-7K2M, G-4M9P, or A-8R3T. */
export function generateShortId(prefix: string, length = 4): string {
  const bytes = new Uint8Array(length);
  if (typeof globalThis.crypto !== "undefined" && globalThis.crypto.getRandomValues) {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < length; i += 1) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  let suffix = "";
  for (let i = 0; i < length; i += 1) {
    const b = bytes[i] ?? i;
    suffix += SAFE_CHARS[b % SAFE_CHARS.length] ?? "X";
  }
  return `${prefix}-${suffix}`;
}
