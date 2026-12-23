/*
Compact site footer rendered inside the source/manifest tour slide: brand
mark, tagline, repository links, license line and back-to-top action.
*/

import type { JSX, MouseEvent } from "react";
import type { Translate } from "@/lib/i18n";
import { DOWNLOAD_LINKS } from "@/lib/site";

interface SiteFooterProps {
  t: Translate;
  onNavigateTop?: () => void;
}

/** Render the footer brand block and link row. */
export default function SiteFooter({ t, onNavigateTop }: SiteFooterProps): JSX.Element {
  const handleTop = (event: MouseEvent<HTMLAnchorElement>) => {
    if (!onNavigateTop) return;
    event.preventDefault();
    onNavigateTop();
  };

  return (
    <footer className="site-footer">
      <div className="footer-top">
        <div className="foot-brand">
          <svg className="brand-mark" viewBox="0 0 64 64" aria-hidden="true">
            <rect className="mark-bg" x="0" y="0" width="64" height="64" rx="16" />
            <g className="mark-bars">
              <rect x="14" y="25" width="5" height="14" rx="2.5" />
              <rect x="22" y="19" width="5" height="26" rx="2.5" />
              <rect x="30" y="13" width="5" height="38" rx="2.5" />
              <rect x="38" y="19" width="5" height="26" rx="2.5" />
              <rect x="46" y="25" width="5" height="14" rx="2.5" />
            </g>
          </svg>
          <div>
            <strong>VoiceRT</strong>
            <p>{t("footer.tagline")}</p>
          </div>
        </div>
        <nav className="foot-links" aria-label={t("footer.navAria")}>
          <a href={DOWNLOAD_LINKS.repo} rel="noopener">GitHub</a>
          <a href={DOWNLOAD_LINKS.releases} rel="noopener">{t("footer.releases")}</a>
          <a href={DOWNLOAD_LINKS.docs} rel="noopener">{t("footer.docs")}</a>
          <a href={DOWNLOAD_LINKS.issues} rel="noopener">{t("footer.issues")}</a>
        </nav>
      </div>
      <div className="footer-bottom mono">
        <span>{t("footer.built")}</span>
        <span>{t("footer.license")}</span>
        <span>© 2026 VoiceRT</span>
        <a className="foot-top" href="#reel" onClick={handleTop}>
          <span>{t("footer.top")}</span>
          <svg className="icon" aria-hidden="true">
            <use href="#i-arrow-down" />
          </svg>
        </a>
      </div>
    </footer>
  );
}
