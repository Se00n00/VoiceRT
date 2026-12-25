"use client";

/*
Sticky site header for the VoiceRT product page: brand, tour phase links,
language listbox, theme toggle and download action. Header scroll state is
driven by classes on this element's DOM node.
*/

import {
  useEffect,
  useRef,
  useState,
  type JSX,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent
} from "react";
import {
  LOCALES,
  type LocaleCode,
  type Translate
} from "@/lib/i18n";
import { PHASE, scrollToPhase } from "@/lib/reel";

interface SiteHeaderProps {
  t: Translate;
  localeCode: LocaleCode;
  onLocaleSelect: (code: LocaleCode) => void;
  onToggleTheme: () => void;
}

/** Render the header with its language picker and theme control. */
export default function SiteHeader({
  t,
  localeCode,
  onLocaleSelect,
  onToggleTheme
}: SiteHeaderProps): JSX.Element {
  const [menuOpen, setMenuOpen] = useState(false);
  const pickerRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLUListElement>(null);
  const headerRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const header = headerRef.current;
    if (!header) return;
    const sync = () => header.classList.toggle("is-scrolled", window.scrollY > 12);
    sync();
    window.addEventListener("scroll", sync, { passive: true });
    return () => window.removeEventListener("scroll", sync);
  }, []);

  useEffect(() => {
    if (!menuOpen) return;
    const handleDocumentClick = (event: MouseEvent) => {
      if (!pickerRef.current?.contains(event.target as Node)) setMenuOpen(false);
    };
    const handleDocumentKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      setMenuOpen(false);
      buttonRef.current?.focus();
    };
    document.addEventListener("click", handleDocumentClick);
    document.addEventListener("keydown", handleDocumentKey);
    return () => {
      document.removeEventListener("click", handleDocumentClick);
      document.removeEventListener("keydown", handleDocumentKey);
    };
  }, [menuOpen]);

  const selectLocale = (code: LocaleCode) => {
    onLocaleSelect(code);
    setMenuOpen(false);
    buttonRef.current?.focus();
  };

  const handleNavigate = (phase: number) => (event: ReactMouseEvent<HTMLAnchorElement>) => {
    event.preventDefault();
    scrollToPhase(phase);
  };

  const handleButtonKeyDown = (event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    if (!menuOpen) setMenuOpen(true);
    window.requestAnimationFrame(() => {
      const options = menuRef.current?.querySelectorAll<HTMLButtonElement>(".lang-opt");
      if (!options || options.length === 0) return;
      const selected = LOCALES.findIndex((locale) => locale.code === localeCode);
      const start = selected >= 0 ? selected : 0;
      const target = event.key === "ArrowDown"
        ? start
        : (start - 1 + options.length) % options.length;
      options[target]?.focus();
    });
  };

  const handleMenuKeyDown = (event: ReactKeyboardEvent<HTMLUListElement>) => {
    if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
    event.preventDefault();
    const options = Array.from(
      event.currentTarget.querySelectorAll<HTMLButtonElement>(".lang-opt")
    );
    const index = options.indexOf(document.activeElement as HTMLButtonElement);
    const delta = event.key === "ArrowDown" ? 1 : -1;
    options[(index + delta + options.length) % options.length]?.focus();
  };

  return (
    <header className="site-header" ref={headerRef}>
      <a className="brand" href="#reel" aria-label="VoiceRT — home" onClick={handleNavigate(PHASE.overview)}>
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
        <span className="brand-word">VoiceRT</span>
        <span className="brand-ver mono">v0.0.1</span>
      </a>

      <nav className="site-nav" aria-label={t("nav.primaryAria")}>
        <a href="#concept" onClick={handleNavigate(PHASE.concept)}>{t("nav.concept")}</a>
        <a href="#reel" onClick={handleNavigate(PHASE.features)}>{t("nav.reel")}</a>
        <a href="#showcase" onClick={handleNavigate(PHASE.showcase)}>{t("nav.showcase")}</a>
        <a href="#download" onClick={handleNavigate(PHASE.download)}>{t("nav.download")}</a>
      </nav>

      <div className="header-actions">
        <div className={`lang-picker${menuOpen ? " is-open" : ""}`} id="langPicker" ref={pickerRef}>
          <button
            className="pill-btn lang-btn"
            id="langBtn"
            type="button"
            aria-haspopup="listbox"
            aria-expanded={menuOpen}
            aria-label={t("nav.langAria")}
            onClick={() => setMenuOpen((open) => !open)}
            onKeyDown={handleButtonKeyDown}
            ref={buttonRef}
          >
            <svg className="icon" aria-hidden="true">
              <use href="#i-globe" />
            </svg>
            <span id="langCode" className="mono">{localeCode.toUpperCase()}</span>
            <svg className="icon icon-chev" aria-hidden="true">
              <use href="#i-chevron" />
            </svg>
          </button>
          <ul
            className="lang-menu"
            id="langMenu"
            role="listbox"
            aria-label="Language"
            aria-hidden={menuOpen ? undefined : true}
            tabIndex={-1}
            inert={!menuOpen}
            onKeyDown={handleMenuKeyDown}
            ref={menuRef}
          >
            {LOCALES.map((locale) => (
              <li key={locale.code} role="none">
                <button
                  className="lang-opt"
                  type="button"
                  role="option"
                  data-lang={locale.code}
                  aria-selected={locale.code === localeCode}
                  onClick={() => selectLocale(locale.code)}
                >
                  <span className="lang-native">{locale.native}</span>
                  <span className="lang-code">{locale.code.toUpperCase()}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>

        <button
          className="pill-btn theme-toggle"
          id="themeToggle"
          type="button"
          aria-label={t("nav.themeAria")}
          onClick={onToggleTheme}
        >
          <svg className="icon only-paper" aria-hidden="true">
            <use href="#i-moon" />
          </svg>
          <svg className="icon only-midnight" aria-hidden="true">
            <use href="#i-sun" />
          </svg>
          <span className="theme-name only-paper">{t("theme.paper")}</span>
          <span className="theme-name only-midnight">{t("theme.midnight")}</span>
        </button>

        <a
          className="btn btn-primary btn-small header-download"
          href="#download"
          onClick={handleNavigate(PHASE.download)}
        >
          <svg className="icon" aria-hidden="true">
            <use href="#i-download" />
          </svg>
          <span>{t("nav.downloadCta")}</span>
        </a>
      </div>
    </header>
  );
}
