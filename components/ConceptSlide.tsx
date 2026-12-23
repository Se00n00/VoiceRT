/*
Concept slide for the VoiceRT sticky tour: the three concept statements and
the theme-aware Paper / Midnight palette swatches.
*/

import type { JSX } from "react";
import type { Translate, TranslationKey } from "@/lib/i18n";

interface ConceptSlideProps {
  t: Translate;
}

const PAPER_SWATCHES = ["#FAFAEE", "#EAE1D7", "#BEB8AD", "#777777", "#333333", "#111111"];

const MIDNIGHT_SWATCHES = ["#070B12", "#0D141F", "#1E3049", "#8999AA", "#C4D2E0", "#38BDF8"];

const CONCEPT_POINTS: readonly { num: string; key: TranslationKey }[] = [
  { num: "01", key: "concept.1" },
  { num: "02", key: "concept.2" },
  { num: "03", key: "concept.3" }
];

/** Render the concept statements and the active theme palette. */
export default function ConceptSlide({ t }: ConceptSlideProps): JSX.Element {
  return (
    <div className="concept-slide">
      <div className="concept-copy">
        <p className="hero-sheet mono">
          <span className="live-sq"></span>
          <span>{t("concept.title")}</span>
        </p>
        <h2 className="concept-heading">{t("concept.note")}</h2>
        <ol className="concept-points">
          {CONCEPT_POINTS.map((point) => (
            <li key={point.num}>
              <span className="concept-num mono">{point.num}</span>
              <span>{t(point.key)}</span>
            </li>
          ))}
        </ol>
      </div>

      <aside className="concept-panel">
        <div className="palette-head mono">
          <span>{t("palette.title")}</span>
          <span className="rule"></span>
          <span className="only-paper">{t("palette.paper")}</span>
          <span className="only-midnight">{t("palette.midnight")}</span>
        </div>
        <div className="swatches only-paper" aria-hidden="true">
          {PAPER_SWATCHES.map((color) => (
            <div className="swatch" key={color}>
              <i style={{ background: color }}></i>
              <span className="mono">{color}</span>
            </div>
          ))}
        </div>
        <div className="swatches only-midnight" aria-hidden="true">
          {MIDNIGHT_SWATCHES.map((color) => (
            <div className="swatch" key={color}>
              <i style={{ background: color }}></i>
              <span className="mono">{color}</span>
            </div>
          ))}
        </div>
        <p className="concept-panel-note mono">{t("hero.kicker")}</p>
      </aside>
    </div>
  );
}
