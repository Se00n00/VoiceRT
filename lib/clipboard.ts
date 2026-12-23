/*
Clipboard boundary for the VoiceRT source command block. Prefers the async
Clipboard API and falls back to a hidden textarea on non-secure origins.
*/

/** Copy text with the Clipboard API, or return false when both paths fail. */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    /* Fall through to the legacy copy path. */
  }
  return copyWithTextarea(text);
}

/** Legacy selection-based copy for browsers without a secure clipboard. */
function copyWithTextarea(text: string): boolean {
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.top = "0";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(area);
    return ok;
  } catch {
    return false;
  }
}
