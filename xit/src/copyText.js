/** Copy text to the clipboard, with a file:// fallback. */

/**
 * Copy `text` to the clipboard.
 * Tries navigator.clipboard.writeText first, then a hidden textarea and
 * document.execCommand('copy') for file:// pages and older browsers.
 * Returns { ok, method } where method is 'clipboard', 'textarea', or null.
 * If both fail, returns { ok: false, method: null, text } so the caller can
 * show the text in a selectable box.
 */
export async function copyText(text, opts = {}) {
  const clip = opts.clipboard !== undefined
    ? opts.clipboard
    : (typeof navigator !== "undefined" ? navigator.clipboard : undefined);
  if (clip && typeof clip.writeText === "function") {
    try {
      await clip.writeText(text);
      return { ok: true, method: "clipboard" };
    } catch {
      // fall through to the textarea path
    }
  }
  const doc = opts.document || (typeof document !== "undefined" ? document : null);
  if (doc && doc.body && typeof doc.execCommand === "function") {
    try {
      const ta = doc.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "0";
      ta.style.left = "-9999px";
      ta.style.opacity = "0";
      doc.body.appendChild(ta);
      ta.focus();
      ta.select();
      ta.setSelectionRange(0, text.length);
      const ok = doc.execCommand("copy");
      ta.remove();
      if (ok) return { ok: true, method: "textarea" };
    } catch {
      // fall through
    }
  }
  return { ok: false, method: null, text };
}
