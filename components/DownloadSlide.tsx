/*
Download slide for the VoiceRT sticky tour: Linux packages (AppImage, .deb,
.rpm), macOS (Apple silicon), Windows, plus iOS and Android companion links.
*/

import type { JSX } from "react";
import type { Translate } from "@/lib/i18n";
import { DOWNLOAD_LINKS } from "@/lib/site";

interface DownloadSlideProps {
  t: Translate;
}

/** Render the desktop platform cards and phone companion panel. */
export default function DownloadSlide({ t }: DownloadSlideProps): JSX.Element {
  return (
    <div className="dl-slide">
      <div className="dl-slide-head">
        <div>
          <p className="section-label mono">
            <span className="live-sq"></span>
            <span>{t("download.label")}</span>
          </p>
          <h2 className="download-title">
            <span>{t("download.titleA")}</span>{" "}
            <span className="download-title-dim">{t("download.titleB")}</span>
          </h2>
        </div>
        <p className="download-lede">{t("download.lede")}</p>
      </div>

      <div className="dl-slide-grid">
        <div className="dl-platforms">
          <article className="dl-card dl-card-linux">
            <div className="dl-card-top">
              <span className="dl-icon">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-linux" />
                </svg>
              </span>
              <span className="dl-tag mono">{t("dl.linuxTag")}</span>
            </div>
            <h3>{t("dl.linuxName")}</h3>
            <p className="dl-meta mono">{t("dl.linuxMeta")}</p>
            <div className="dl-pkgs" role="group" aria-label={t("dl.linuxCta")}>
              <a className="dl-pkg" href={DOWNLOAD_LINKS.linuxAppImage} rel="noopener">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-download" />
                </svg>
                <span>AppImage</span>
              </a>
              <a className="dl-pkg" href={DOWNLOAD_LINKS.linuxDeb} rel="noopener">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-download" />
                </svg>
                <span>.deb</span>
              </a>
              <a className="dl-pkg" href={DOWNLOAD_LINKS.linuxRpm} rel="noopener">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-download" />
                </svg>
                <span>.rpm</span>
              </a>
            </div>
          </article>

          <article className="dl-card">
            <div className="dl-card-top">
              <span className="dl-icon">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-apple" />
                </svg>
              </span>
              <span className="dl-tag mono">{t("dl.macTag")}</span>
            </div>
            <h3>{t("dl.macName")}</h3>
            <p className="dl-meta mono">{t("dl.macMeta")}</p>
            <div className="dl-pkgs" role="group" aria-label={t("dl.macCta")}>
              <a className="dl-pkg" href={DOWNLOAD_LINKS.macosArm64} rel="noopener">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-download" />
                </svg>
                <span>Apple silicon</span>
              </a>
            </div>
          </article>

          <article className="dl-card">
            <div className="dl-card-top">
              <span className="dl-icon">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-windows" />
                </svg>
              </span>
              <span className="dl-tag mono">{t("dl.winTag")}</span>
            </div>
            <h3>{t("dl.winName")}</h3>
            <p className="dl-meta mono">{t("dl.winMeta")}</p>
            <a
              className="btn btn-primary dl-btn"
              href={DOWNLOAD_LINKS.windows}
              rel="noopener"
            >
              <svg className="icon" aria-hidden="true">
                <use href="#i-download" />
              </svg>
              <span>{t("dl.winCta")}</span>
            </a>
          </article>
        </div>

        <aside className="dl-mobile-panel">
          <article className="dl-mobile-item">
            <div className="dl-card-top">
              <span className="dl-icon dl-icon-sm">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-apple" />
                </svg>
              </span>
              <span className="dl-tag mono">{t("dl.iosTag")}</span>
            </div>
            <h3>{t("dl.iosName")}</h3>
            <p className="dl-meta">{t("dl.iosMeta")}</p>
            <div className="dl-mobile-links">
              <a className="text-link" href={DOWNLOAD_LINKS.iosIpa} rel="noopener">
                <span>{t("dl.iosCta")}</span>
                <svg className="icon" aria-hidden="true">
                  <use href="#i-download" />
                </svg>
              </a>
              <a className="text-link" href={DOWNLOAD_LINKS.iosGuide} rel="noopener">
                <span>{t("dl.iosGuide")}</span>
                <svg className="icon" aria-hidden="true">
                  <use href="#i-arrow-up-right" />
                </svg>
              </a>
            </div>
          </article>

          <article className="dl-mobile-item">
            <div className="dl-card-top">
              <span className="dl-icon dl-icon-sm">
                <svg className="icon" aria-hidden="true">
                  <use href="#i-android" />
                </svg>
              </span>
              <span className="dl-tag mono">{t("dl.androidTag")}</span>
            </div>
            <h3>{t("dl.androidName")}</h3>
            <p className="dl-meta">{t("dl.androidMeta")}</p>
            <div className="dl-mobile-links">
              <a className="text-link" href={DOWNLOAD_LINKS.androidGuide} rel="noopener">
                <span>{t("dl.androidCta")}</span>
                <svg className="icon" aria-hidden="true">
                  <use href="#i-arrow-up-right" />
                </svg>
              </a>
            </div>
          </article>
        </aside>
      </div>
    </div>
  );
}
