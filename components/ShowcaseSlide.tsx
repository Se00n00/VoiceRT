/*
Showcase slide for the VoiceRT sticky tour: plays the real complex-task demo
video beside the task summary, specialist pipeline and measured stats.

Contract: pure presentation. The video and poster live under
public/assets/demo; copy comes from the active locale dictionary.
*/

import type { JSX } from "react";
import type { Translate } from "@/lib/i18n";

interface ShowcaseSlideProps {
  t: Translate;
}

const PIPELINE = [
  "sc.step1",
  "sc.step2",
  "sc.step3",
  "sc.step4",
  "sc.step5"
] as const;

/** Render the recorded complex-task demo and its run breakdown. */
export default function ShowcaseSlide({ t }: ShowcaseSlideProps): JSX.Element {
  return (
    <div className="showcase-slide">
      <div className="showcase-copy">
        <p className="copy-meta mono">
          <span className="copy-num">SC</span>
          <span className="copy-rule"></span>
          <span>{t("sc.tag")}</span>
        </p>
        <h2 className="copy-title showcase-title">
          <span>{t("sc.titleA")}</span>
          <br />
          <span className="showcase-title-dim">{t("sc.titleB")}</span>
        </h2>
        <p className="copy-desc">{t("sc.desc")}</p>
        <ol className="showcase-flow" aria-label={t("sc.reelTag")}>
          {PIPELINE.map((key, index) => (
            <li key={key}>
              <span className="sf-num mono">{String(index + 1).padStart(2, "0")}</span>
              <span>{t(key)}</span>
            </li>
          ))}
        </ol>
        <div className="copy-metrics showcase-metrics">
          <div className="metric-box">
            <strong>{t("sc.m1n")}</strong>
            <span>{t("sc.m1l")}</span>
          </div>
          <div className="metric-box">
            <strong>{t("sc.m2n")}</strong>
            <span>{t("sc.m2l")}</span>
          </div>
        </div>
      </div>

      <div className="showcase-media">
        <div className="showcase-frame">
          <div className="showcase-topbar mono">
            <span className="showcase-rec" aria-hidden="true"></span>
            <span>{t("sc.reelTag")}</span>
            <span className="showcase-time">55s · 1440×900</span>
          </div>
          <video
            className="showcase-video"
            src="/assets/demo/voicert-complex-task.mp4"
            poster="/assets/demo/voicert-complex-task-poster.jpg"
            autoPlay
            muted
            loop
            playsInline
            controls
            preload="metadata"
            aria-label={t("sc.videoLabel")}
          />
        </div>
        <p className="showcase-caption mono">
          <span className="live-sq"></span>
          <span>{t("sc.caption")}</span>
        </p>
      </div>
    </div>
  );
}
