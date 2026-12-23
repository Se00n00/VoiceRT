/*
Opening overview slide for the VoiceRT sticky tour: hero headline, lede,
download and reel actions, platform meta and the real desktop app screenshot.
*/

import type { JSX, MouseEvent } from "react";
import type { Translate } from "@/lib/i18n";
import { PHASE } from "@/lib/reel";

interface OverviewSlideProps {
  t: Translate;
  onNavigate: (phase: number) => void;
}

/** Render the overview copy beside a real application screenshot. */
export default function OverviewSlide({ t, onNavigate }: OverviewSlideProps): JSX.Element {
  const go = (phase: number) => (event: MouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    onNavigate(phase);
  };

  return (
    <div className="overview-slide">
      <div className="overview-copy">
        <p className="hero-sheet mono">
          <span className="live-sq"></span>
          <span>{t("hero.sheet")}</span>
        </p>
        <h1 className="hero-title">
          Voice<span className="title-rt">RT</span>
        </h1>
        <p className="hero-kicker mono">{t("hero.kicker")}</p>
        <p className="hero-tagline">
          <span>{t("hero.taglineA")}</span>
          <br />
          <span className="tagline-mark">{t("hero.taglineB")}</span>
        </p>
        <p className="hero-lede">{t("hero.lede")}</p>

        <div className="hero-actions">
          <a
            className="btn btn-primary btn-lg"
            href="#download"
            onClick={go(PHASE.download)}
          >
            <svg className="icon" aria-hidden="true">
              <use href="#i-download" />
            </svg>
            <span>{t("hero.ctaPrimary")}</span>
          </a>
          <a
            className="btn btn-ghost btn-lg"
            href="#reel"
            onClick={go(PHASE.features)}
          >
            <span>{t("hero.ctaSecondary")}</span>
            <svg className="icon" aria-hidden="true">
              <use href="#i-arrow-down" />
            </svg>
          </a>
        </div>

        <div className="hero-meta mono">
          <span>
            <svg className="icon" aria-hidden="true">
              <use href="#i-linux" />
            </svg>{" "}
            <span>{t("hero.meta1")}</span>
          </span>
          <span className="meta-sep"></span>
          <span>{t("hero.meta2")}</span>
        </div>
      </div>

      <figure className="shot-panel">
        <div className="shot-frame">
          <div className="shot-chrome mono" aria-hidden="true">
            <i></i>
            <i></i>
            <i></i>
            <span>VoiceRT · v0.0.1</span>
          </div>
          <img
            className="shot-img"
            src="/assets/img/app-screenshot.png"
            width={1920}
            height={1080}
            alt={t("shot.alt")}
            loading="eager"
            decoding="async"
          />
        </div>
        <figcaption className="shot-caption mono">
          <span className="live-sq"></span>
          <span>{t("shot.caption")}</span>
          <span className="shot-mode">{t("reel.desktop")}</span>
        </figcaption>
      </figure>
    </div>
  );
}
