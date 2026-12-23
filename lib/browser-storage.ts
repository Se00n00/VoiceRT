/*
localStorage boundary helpers for the VoiceRT product page. Keeps private
mode and quota failures from breaking theme or language persistence.
*/

/** Read one stored string, returning null when storage is unavailable. */
export function readStored(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

/** Persist one string, ignoring private-mode or quota failures. */
export function writeStored(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* Storage is optional; the page still works without persistence. */
  }
}
