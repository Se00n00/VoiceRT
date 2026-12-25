"use client";

/*
Scroll-driven product tour for the VoiceRT landing page. One sticky screen
holds every phase — overview, concept, six feature slides, download and
source/manifest — over a single tall scroll track.
*/

import {
  useEffect,
  useRef,
  useState,
  type JSX
} from "react";
import ConceptSlide from "@/components/ConceptSlide";
import DownloadSlide from "@/components/DownloadSlide";
import OverviewSlide from "@/components/OverviewSlide";
import ReelScenes from "@/components/ReelScenes";
import ShowcaseSlide from "@/components/ShowcaseSlide";
import SourceSlide from "@/components/SourceSlide";
import type { Translate, TranslationKey } from "@/lib/i18n";
import {
  PHASE,
  PHASE_COUNT,
  scrollToPhase
} from "@/lib/reel";

interface FeatureReelProps {
  t: Translate;
}

type DeviceKind = "desktop" | "mobile";

interface FeatureSpec {
  tag: TranslationKey;
  title: TranslationKey;
  desc: TranslationKey;
  metrics: readonly { value: TranslationKey; label: TranslationKey }[];
  keywords: readonly [TranslationKey, TranslationKey, TranslationKey];
  step: TranslationKey;
}

const FEATURES: readonly FeatureSpec[] = [
  {
    tag: "f1.tag",
    title: "f1.title",
    desc: "f1.desc",
    metrics: [
      { value: "f1.m1n", label: "f1.m1l" },
      { value: "f1.m2n", label: "f1.m2l" }
    ],
    keywords: ["f1.k1", "f1.k2", "f1.k3"],
    step: "step.1"
  },
  {
    tag: "f2.tag",
    title: "f2.title",
    desc: "f2.desc",
    metrics: [
      { value: "f2.m1n", label: "f2.m1l" },
      { value: "f2.m2n", label: "f2.m2l" }
    ],
    keywords: ["f2.k1", "f2.k2", "f2.k3"],
    step: "step.2"
  },
  {
    tag: "f3.tag",
    title: "f3.title",
    desc: "f3.desc",
    metrics: [
      { value: "f3.m1n", label: "f3.m1l" },
      { value: "f3.m2n", label: "f3.m2l" }
    ],
    keywords: ["f3.k1", "f3.k2", "f3.k3"],
    step: "step.3"
  },
  {
    tag: "f4.tag",
    title: "f4.title",
    desc: "f4.desc",
    metrics: [
      { value: "f4.m1n", label: "f4.m1l" },
      { value: "f4.m2n", label: "f4.m2l" }
    ],
    keywords: ["f4.k1", "f4.k2", "f4.k3"],
    step: "step.4"
  },
  {
    tag: "f5.tag",
    title: "f5.title",
    desc: "f5.desc",
    metrics: [
      { value: "f5.m1n", label: "f5.m1l" },
      { value: "f5.m2n", label: "f5.m2l" }
    ],
    keywords: ["f5.k1", "f5.k2", "f5.k3"],
    step: "step.5"
  },
  {
    tag: "f6.tag",
    title: "f6.title",
    desc: "f6.desc",
    metrics: [
      { value: "f6.m1n", label: "f6.m1l" },
      { value: "f6.m2n", label: "f6.m2l" }
    ],
    keywords: ["f6.k1", "f6.k2", "f6.k3"],
    step: "step.6"
  }
];

const TOTAL = FEATURES.length;

const STEP_KEYS: readonly TranslationKey[] = [
  "step.overview",
  "nav.concept",
  "step.1",
  "step.2",
  "step.3",
  "step.4",
  "step.5",
  "step.6",
  "nav.showcase",
  "nav.download",
  "step.source"
];

/** Pad a 1-based step number to two digits. */
function pad(value: number): string {
  return String(value).padStart(2, "0");
}

/** Render the sticky product tour and wire scroll progress to its phases. */
export default function FeatureReel({ t }: FeatureReelProps): JSX.Element {
  const [activePhase, setActivePhase] = useState(0);
  const [device, setDevice] = useState<DeviceKind>("desktop");
  const trackRef = useRef<HTMLElement>(null);
  const stickyRef = useRef<HTMLDivElement>(null);
  const fillRef = useRef<HTMLElement>(null);

  useEffect(() => {
    setDevice(window.matchMedia("(max-width: 760px)").matches ? "mobile" : "desktop");
  }, []);

  useEffect(() => {
    let ticking = false;

    const sync = () => {
      const track = trackRef.current;
      const sticky = stickyRef.current;
      if (!track || !sticky) return;
      const travel = track.offsetHeight - sticky.offsetHeight;
      const scrolled = Math.min(Math.max(-track.getBoundingClientRect().top, 0), travel);
      const progress = travel > 0 ? scrolled / travel : 0;
      const phase = Math.min(
        PHASE_COUNT - 1,
        Math.floor(progress * PHASE_COUNT)
      );
      setActivePhase((current) => (current === phase ? current : phase));
      if (fillRef.current) {
        fillRef.current.style.width = `${Math.round(progress * 100)}%`;
      }
    };

    const requestSync = () => {
      if (ticking) return;
      ticking = true;
      window.requestAnimationFrame(() => {
        ticking = false;
        sync();
      });
    };

    sync();
    window.addEventListener("scroll", requestSync, { passive: true });
    window.addEventListener("resize", requestSync);
    return () => {
      window.removeEventListener("scroll", requestSync);
      window.removeEventListener("resize", requestSync);
    };
  }, []);

  const goTo = (phase: number) => {
    scrollToPhase(phase);
  };

  const inFeatures = activePhase >= PHASE.features && activePhase < PHASE.features + TOTAL;
  const activeFeature = inFeatures ? activePhase - PHASE.features : -1;

  return (
    <section
      className="reel-track"
      id="reel"
      aria-label={t("reel.label")}
      ref={trackRef}
      style={{ height: `${PHASE_COUNT * 100}vh` }}
    >
      <div className="reel-sticky" id="reelSticky" ref={stickyRef}>
        <div className="reel-top">
          <div className="reel-top-label mono">
            <span className="rec-dot"></span>
            <span className="reel-top-name">{t("reel.label")}</span>
            <span className="slash">/</span>
            <span id="reelCount">{`${pad(activePhase + 1)} / ${pad(PHASE_COUNT)}`}</span>
          </div>
          <div
            className={`reel-controls${inFeatures ? "" : " is-hidden"}`}
            inert={!inFeatures}
            aria-hidden={!inFeatures}
          >
            <span className="reel-preview-note mono">{t("reel.preview")}</span>
            <div
              className="seg device-switch"
              role="group"
              aria-label={t("reel.deviceLabel")}
            >
              <button
                className={`seg-btn${device === "desktop" ? " is-active" : ""}`}
                type="button"
                data-device-btn="desktop"
                aria-pressed={device === "desktop"}
                onClick={() => setDevice("desktop")}
              >
                <svg className="icon" aria-hidden="true">
                  <use href="#i-monitor" />
                </svg>
                <span>{t("reel.desktop")}</span>
              </button>
              <button
                className={`seg-btn${device === "mobile" ? " is-active" : ""}`}
                type="button"
                data-device-btn="mobile"
                aria-pressed={device === "mobile"}
                onClick={() => setDevice("mobile")}
              >
                <svg className="icon" aria-hidden="true">
                  <use href="#i-phone" />
                </svg>
                <span>{t("reel.mobile")}</span>
              </button>
            </div>
          </div>
        </div>

        <div className="reel-stage">
          <div
            className={`reel-phase reel-phase--overview${activePhase === PHASE.overview ? " is-active" : ""}`}
            data-phase={PHASE.overview}
            aria-hidden={activePhase !== PHASE.overview}
            inert={activePhase !== PHASE.overview}
          >
            <OverviewSlide t={t} onNavigate={goTo} />
          </div>

          <div
            className={`reel-phase reel-phase--concept${activePhase === PHASE.concept ? " is-active" : ""}`}
            id="concept"
            data-phase={PHASE.concept}
            aria-hidden={activePhase !== PHASE.concept}
            inert={activePhase !== PHASE.concept}
          >
            <ConceptSlide t={t} />
          </div>

          <div
            className={`reel-phase reel-phase--features${inFeatures ? " is-active" : ""}`}
            data-phase={PHASE.features}
            aria-hidden={!inFeatures}
            inert={!inFeatures}
          >
            <div className="reel-grid">
              <div className="reel-copy">
                <div className="copy-stack">
                  {FEATURES.map((feature, index) => {
                    const active = index === activeFeature;
                    return (
                      <article
                        className={`copy-slide${active ? " is-active" : ""}`}
                        data-copy={index}
                        aria-hidden={!active}
                        inert={!active}
                        key={feature.tag}
                      >
                        <p className="copy-meta mono">
                          <span className="copy-num">{pad(index + 1)}</span>
                          <span className="copy-rule"></span>
                          <span>{t(feature.tag)}</span>
                        </p>
                        <h2 className="copy-title">{t(feature.title)}</h2>
                        <p className="copy-desc">{t(feature.desc)}</p>
                        <div className="copy-metrics">
                          {feature.metrics.map((metric) => (
                            <div className="metric-box" key={metric.label}>
                              <strong>{t(metric.value)}</strong>
                              <span>{t(metric.label)}</span>
                            </div>
                          ))}
                        </div>
                        <div className="copy-kws">
                          <span className="kw-label mono">{t("keywords.label")}</span>
                          {feature.keywords.map((keyword) => (
                            <span className="kw" key={keyword}>{t(keyword)}</span>
                          ))}
                        </div>
                      </article>
                    );
                  })}
                </div>
              </div>

              <div className="reel-device-col">
                <div className="device-slot">
                  <div
                    className="device"
                    id="device"
                    data-device={device}
                    role="img"
                    aria-label={t("reel.preview")}
                  >
                    <span className="device-notch" aria-hidden="true"></span>
                    <div className="screen">
                      <ReelScenes t={t} activeIndex={activeFeature} />
                    </div>
                  </div>
                </div>
                <p className="device-caption mono">
                  <span>{t("reel.preview")}</span> ·{" "}
                  <span id="deviceCaption">
                    {t(device === "mobile" ? "reel.mobile" : "reel.desktop")}
                  </span>
                </p>
              </div>
            </div>
          </div>

          <div
            className={`reel-phase reel-phase--showcase${activePhase === PHASE.showcase ? " is-active" : ""}`}
            data-phase={PHASE.showcase}
            aria-hidden={activePhase !== PHASE.showcase}
            inert={activePhase !== PHASE.showcase}
          >
            <ShowcaseSlide t={t} />
          </div>

          <div
            className={`reel-phase reel-phase--download${activePhase === PHASE.download ? " is-active" : ""}`}
            id="download"
            data-phase={PHASE.download}
            aria-hidden={activePhase !== PHASE.download}
            inert={activePhase !== PHASE.download}
          >
            <DownloadSlide t={t} />
          </div>

          <div
            className={`reel-phase reel-phase--source${activePhase === PHASE.source ? " is-active" : ""}`}
            data-phase={PHASE.source}
            aria-hidden={activePhase !== PHASE.source}
            inert={activePhase !== PHASE.source}
          >
            <SourceSlide t={t} onNavigate={goTo} />
          </div>
        </div>

        <div className="reel-bottom">
          <div className="reel-progress" aria-hidden="true">
            <i id="reelProgressFill" ref={fillRef}></i>
          </div>
          <nav className="reel-steps" aria-label={t("reel.label")}>
            {STEP_KEYS.map((key, index) => {
              const active = index === activePhase;
              return (
                <button
                  className={`reel-step${active ? " is-active" : ""}`}
                  type="button"
                  data-step={index}
                  aria-current={active ? "step" : undefined}
                  key={key}
                  onClick={() => goTo(index)}
                >
                  <span className="step-num mono">{pad(index + 1)}</span>
                  <span className="step-name">{t(key)}</span>
                </button>
              );
            })}
          </nav>
          <span className="reel-hint mono">
            <span>{t("reel.hint")}</span>
            <svg className="icon" aria-hidden="true">
              <use href="#i-arrow-down" />
            </svg>
          </span>
        </div>
      </div>
    </section>
  );
}
