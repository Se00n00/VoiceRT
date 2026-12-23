/*
Inline SVG icon sprite for the VoiceRT product page. Mounted once in the root
layout; every component references symbols with <use href="#i-name">.
*/

import type { JSX } from "react";

/** Render the hidden sprite containing all page icons. */
export default function IconSprite(): JSX.Element {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      className="sprite"
      aria-hidden="true"
      focusable="false"
    >
      <symbol id="i-download" viewBox="0 0 24 24">
        <path d="M12 3v12m0 0 4.5-4.5M12 15l-4.5-4.5M4 20h16" />
      </symbol>
      <symbol id="i-arrow-right" viewBox="0 0 24 24">
        <path d="M4 12h15m0 0-5.5-5.5M19 12l-5.5 5.5" />
      </symbol>
      <symbol id="i-arrow-down" viewBox="0 0 24 24">
        <path d="M12 4v15m0 0 5.5-5.5M12 19l-5.5-5.5" />
      </symbol>
      <symbol id="i-arrow-up-right" viewBox="0 0 24 24">
        <path d="M7 17 17 7m0 0H8.5M17 7v8.5" />
      </symbol>
      <symbol id="i-sun" viewBox="0 0 24 24">
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M18.7 5.3l-1.4 1.4M6.7 17.3l-1.4 1.4" />
      </symbol>
      <symbol id="i-moon" viewBox="0 0 24 24">
        <path d="M20 14.2A8.2 8.2 0 0 1 9.8 4 8.2 8.2 0 1 0 20 14.2Z" />
      </symbol>
      <symbol id="i-globe" viewBox="0 0 24 24">
        <circle cx="12" cy="12" r="9" />
        <path d="M3 12h18M12 3c3.2 3.3 3.2 14.7 0 18M12 3c-3.2 3.3-3.2 14.7 0 18" />
      </symbol>
      <symbol id="i-chevron" viewBox="0 0 24 24">
        <path d="m6 9 6 6 6-6" />
      </symbol>
      <symbol id="i-check" viewBox="0 0 24 24">
        <path d="m4.5 12.5 5 5 10-11" />
      </symbol>
      <symbol id="i-copy" viewBox="0 0 24 24">
        <rect x="8.5" y="8.5" width="11" height="11" rx="2" />
        <path d="M15.5 8.5v-2a2 2 0 0 0-2-2h-7a2 2 0 0 0-2 2v7a2 2 0 0 0 2 2h2" />
      </symbol>
      <symbol id="i-github" viewBox="0 0 24 24">
        <path
          fill="currentColor"
          stroke="none"
          d="M12 .8a11.3 11.3 0 0 0-3.57 22c.56.1.77-.25.77-.55v-2c-3.14.68-3.8-1.33-3.8-1.33-.51-1.3-1.25-1.65-1.25-1.65-1.02-.7.08-.69.08-.69 1.13.08 1.73 1.17 1.73 1.17 1.01 1.72 2.64 1.23 3.28.94.1-.73.39-1.23.71-1.51-2.51-.29-5.15-1.26-5.15-5.58 0-1.23.44-2.24 1.16-3.03-.12-.29-.5-1.44.11-2.99 0 0 .95-.3 3.11 1.16a10.8 10.8 0 0 1 5.66 0c2.16-1.46 3.1-1.16 3.1-1.16.62 1.55.24 2.7.12 2.99.72.79 1.16 1.8 1.16 3.03 0 4.33-2.65 5.29-5.17 5.57.4.35.76 1.04.76 2.1v3.11c0 .3.2.66.78.55A11.3 11.3 0 0 0 12 .8Z"
        />
      </symbol>
      <symbol id="i-linux" viewBox="0 0 24 24">
        <path d="M9.2 4.3c0-1.3.9-2.3 2.8-2.3s2.8 1 2.8 2.3c0 1.3-.5 2.1-.5 3.2 0 1 1.2 2.2 2.4 4.1 1 1.6 2.1 2.6 2.1 4.5 0 2.4-2 4.4-4.6 4.4-1.2 0-2.2-.4-3.2-.4s-2 .4-3.1.4c-2.2 0-3.9-1.5-3.9-3.8 0-1.9 1.2-2.9 2.2-4.5 1.2-1.9 2.1-3.1 2.1-4.3 0-1.1-1.1-1.8-1.1-3.1" />
        <path d="M9.5 7.6c.5-.7 1.2-.8 1.7-.4.3.2.5.5.7.9M14.5 7.6c-.5-.7-1.2-.8-1.7-.4-.3.2-.5.5-.7.9M10.6 11h.01M13.4 11h.01M10.5 12.7c1 .8 2 .8 3 0" />
      </symbol>
      <symbol id="i-windows" viewBox="0 0 24 24">
        <path d="M3.5 5.5 10.5 4v7.4H3.5V5.5Zm0 7.4h7v7.4l-7-1.5v-5.9Zm8.5 0h8.5V20L12 18.5v-5.6Zm0-10.4L20.5 1v10.4H12V2.5Z" />
      </symbol>
      <symbol id="i-android" viewBox="0 0 24 24">
        <path d="M5 10a7 7 0 0 1 14 0v8.5a1.5 1.5 0 0 1-3 0V16h-8v2.5a1.5 1.5 0 0 1-3 0V10Z" />
        <path d="m6.5 6-1.2-2M17.5 6l1.2-2M9.5 10h.01M14.5 10h.01" />
      </symbol>
      <symbol id="i-apple" viewBox="0 0 24 24">
        <path d="M12 20.9c1.5 0 2.8 1.1 4 1.1 3 0 6-8 6-12.2A4.9 4.9 0 0 0 17 5c-2.2 0-4 1.4-5 2-1-.6-2.8-2-5-2a4.9 4.9 0 0 0-5 4.8C2 14 5 22 8 22c1.2 0 2.5-1.1 4-1.1Z" />
        <path d="M10 2c1 .5 2 2 2 5" />
      </symbol>
      <symbol id="i-monitor" viewBox="0 0 24 24">
        <rect x="2.5" y="4" width="19" height="13" rx="2" />
        <path d="M8 21h8M12 17v4" />
      </symbol>
      <symbol id="i-phone" viewBox="0 0 24 24">
        <rect x="6.5" y="2" width="11" height="20" rx="2.5" />
        <path d="M10.5 18.5h3M10 5h4" />
      </symbol>
      <symbol id="i-mic" viewBox="0 0 24 24">
        <rect x="9" y="3" width="6" height="11" rx="3" />
        <path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M9 21h6" />
      </symbol>
      <symbol id="i-chat" viewBox="0 0 24 24">
        <path d="M4 5h16v11H9l-5 4V5Z" />
        <path d="M8 9h8M8 12h5" />
      </symbol>
      <symbol id="i-terminal" viewBox="0 0 24 24">
        <rect x="3" y="4" width="18" height="16" rx="2" />
        <path d="m7 9 3 3-3 3M12.5 15H17" />
      </symbol>
      <symbol id="i-layers" viewBox="0 0 24 24">
        <path d="m12 3 9 5-9 5-9-5 9-5ZM3 12l9 5 9-5M3 16l9 5 9-5" />
      </symbol>
      <symbol id="i-settings" viewBox="0 0 24 24">
        <circle cx="12" cy="12" r="3" />
        <path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4M5.5 5.5l1.7 1.7M16.8 16.8l1.7 1.7M18.5 5.5l-1.7 1.7M7.2 16.8l-1.7 1.7" />
      </symbol>
      <symbol id="i-shield" viewBox="0 0 24 24">
        <path d="M12 2.8 20 6v6c0 4.5-3.2 7.6-8 9.2-4.8-1.6-8-4.7-8-9.2V6l8-3.2Z" />
        <path d="m8.5 12 2.4 2.4 4.6-5" />
      </symbol>
      <symbol id="i-key" viewBox="0 0 24 24">
        <circle cx="8" cy="15" r="4" />
        <path d="m11 12 8-8M16 7l3 3M13.5 9.5 16 12" />
      </symbol>
      <symbol id="i-cursor" viewBox="0 0 24 24">
        <path d="m5 3 14 8-6 1.5L10 19 5 3Z" />
      </symbol>
      <symbol id="i-bot" viewBox="0 0 24 24">
        <rect x="4.5" y="8" width="15" height="11" rx="3" />
        <path d="M12 4.5V8M9 13h.01M15 13h.01M9.5 16h5M2.5 12v3M21.5 12v3" />
        <circle cx="12" cy="3" r="1.2" />
      </symbol>
      <symbol id="i-signal" viewBox="0 0 24 24">
        <path d="M4 18v-3M9.3 18v-6M14.7 18V9M20 18V5" />
      </symbol>
      <symbol id="i-wifi" viewBox="0 0 24 24">
        <path d="M3.5 9.5a12.5 12.5 0 0 1 17 0M6.5 13a8 8 0 0 1 11 0M9.5 16.5a3.6 3.6 0 0 1 5 0M12 20h.01" />
      </symbol>
      <symbol id="i-battery" viewBox="0 0 24 24">
        <rect x="2.5" y="7.5" width="17" height="9" rx="2" />
        <path d="M22 11v2M6 11v2M9.5 11v2M13 11v2" />
      </symbol>
      <symbol id="i-code" viewBox="0 0 24 24">
        <path d="m8.5 7-5 5 5 5M15.5 7l5 5-5 5M13.5 4l-3 16" />
      </symbol>
      <symbol id="i-spark" viewBox="0 0 24 24">
        <path d="M12 2.5 14 9l6.5 2-6.5 2-2 6.5-2-6.5L3.5 11 10 9l2-6.5ZM19 17l.7 2.3L22 20l-2.3.7L19 23l-.7-2.3L16 20l2.3-.7L19 17Z" />
      </symbol>
    </svg>
  );
}
