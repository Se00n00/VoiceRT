/*
Source and release slide for the VoiceRT sticky tour: run-from-source
commands with copy feedback, install caveats, manifest links and compact
site footer.
*/

import {
  useEffect,
  useRef,
  useState,
  type JSX
} from "react";
import SiteFooter from "@/components/SiteFooter";
import { copyText } from "@/lib/clipboard";
import type { Translate } from "@/lib/i18n";
import { DOWNLOAD_LINKS, SOURCE_COMMANDS } from "@/lib/site";

interface SourceSlideProps {
  t: Translate;
  onNavigate: (phase: number) => void;
}

const CAVEATS = ["dl.caveat1", "dl.caveat2", "dl.caveat3", "dl.caveat4"] as const;

/** Render the source block, caveats, release manifest and footer. */
export default function SourceSlide({ t, onNavigate }: SourceSlideProps): JSX.Element {
  const [copied, setCopied] = useState(false);
  const resetTimer = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (resetTimer.current !== null) window.clearTimeout(resetTimer.current);
    };
  }, []);

  const handleCopy = async (): Promise<void> => {
    const ok = await copyText(SOURCE_COMMANDS);
    if (!ok) return;
    setCopied(true);
    if (resetTimer.current !== null) window.clearTimeout(resetTimer.current);
    resetTimer.current = window.setTimeout(() => {
      setCopied(false);
      resetTimer.current = null;
    }, 1700);
  };

  return (
    <div className="source-slide">
      <div className="source-grid">
        <div className="source-main">
          <article className="dl-source">
            <div className="dl-source-head">
              <div>
                <span className="dl-tag mono">{t("dl.sourceTag")}</span>
                <h3>{t("dl.sourceTitle")}</h3>
                <p className="dl-meta mono">{t("dl.sourceMeta")}</p>
              </div>
              <button
                className={`copy-btn${copied ? " is-copied" : ""}`}
                id="copySource"
                type="button"
                onClick={() => {
                  void handleCopy();
                }}
              >
                <svg className="icon" aria-hidden="true">
                  <use href="#i-copy" />
                </svg>
                <span id="copySourceLabel">
                  {copied ? t("dl.sourceCopied") : t("dl.sourceCopy")}
                </span>
              </button>
            </div>
            <pre className="code-block mono">
              <code id="sourceCommands">{SOURCE_COMMANDS}</code>
            </pre>
            <a className="text-link" href={DOWNLOAD_LINKS.sourceGuide} rel="noopener">
              <span>{t("dl.sourceLink")}</span>
              <svg className="icon" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
          </article>

          <div className="dl-caveats">
            <p className="caveat-label mono">{t("dl.caveatLabel")}</p>
            <ul>
              {CAVEATS.map((key) => (
                <li key={key}>{t(key)}</li>
              ))}
            </ul>
          </div>
        </div>

        <aside className="manifest">
          <div className="manifest-head mono">
            <span>{t("manifest.label")}</span>
            <span className="rule"></span>
            <span>09</span>
          </div>
          <dl className="manifest-list">
            <div>
              <dt>{t("manifest.versionLabel")}</dt>
              <dd>{t("manifest.versionVal")}</dd>
            </div>
            <div>
              <dt>{t("manifest.dateLabel")}</dt>
              <dd>{t("manifest.dateVal")}</dd>
            </div>
            <div>
              <dt>{t("manifest.engineLabel")}</dt>
              <dd>{t("manifest.engineVal")}</dd>
            </div>
            <div>
              <dt>{t("manifest.licenseLabel")}</dt>
              <dd>{t("manifest.licenseVal")}</dd>
            </div>
          </dl>
          <div className="manifest-links">
            <p className="caveat-label mono">{t("manifest.linksLabel")}</p>
            <a href={DOWNLOAD_LINKS.repo} rel="noopener">
              <svg className="icon" aria-hidden="true">
                <use href="#i-github" />
              </svg>
              <span>{t("manifest.github")}</span>
              <svg className="icon ext" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
            <a href={DOWNLOAD_LINKS.releases} rel="noopener">
              <svg className="icon" aria-hidden="true">
                <use href="#i-download" />
              </svg>
              <span>{t("manifest.releases")}</span>
              <svg className="icon ext" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
            <a href={DOWNLOAD_LINKS.docs} rel="noopener">
              <svg className="icon" aria-hidden="true">
                <use href="#i-layers" />
              </svg>
              <span>{t("manifest.docs")}</span>
              <svg className="icon ext" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
            <a href={DOWNLOAD_LINKS.issues} rel="noopener">
              <svg className="icon" aria-hidden="true">
                <use href="#i-chat" />
              </svg>
              <span>{t("manifest.issues")}</span>
              <svg className="icon ext" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
            <a href={DOWNLOAD_LINKS.x} rel="noopener">
              <svg className="icon" aria-hidden="true">
                <use href="#i-spark" />
              </svg>
              <span>{t("manifest.x")}</span>
              <svg className="icon ext" aria-hidden="true">
                <use href="#i-arrow-up-right" />
              </svg>
            </a>
          </div>
          <p className="manifest-note mono">
            VOICERT / 0.0.1 / <span>{t("manifest.engineVal")}</span>
          </p>
        </aside>
      </div>

      <SiteFooter t={t} onNavigateTop={() => onNavigate(0)} />
    </div>
  );
}
