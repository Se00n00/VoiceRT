"use client";

/*
Client shell for the VoiceRT product page. Owns the persisted theme and
language state, keeps <html lang>, document title and theme-color meta in
sync, and composes the header, main sections and footer.
*/

import {
  useCallback,
  useEffect,
  useState,
  type JSX
} from "react";
import FeatureReel from "@/components/FeatureReel";
import SiteHeader from "@/components/SiteHeader";
import { readStored, writeStored } from "@/lib/browser-storage";
import {
  DEFAULT_LOCALE,
  STORE_LANG,
  getLocale,
  isLocaleCode,
  translate,
  type LocaleCode,
  type Translate
} from "@/lib/i18n";
import { STORE_THEME, THEME_COLORS, type Theme } from "@/lib/site";

/** Pick the stored locale, else the browser language, else English. */
function detectLocale(): LocaleCode {
  const stored = readStored(STORE_LANG);
  if (stored && isLocaleCode(stored)) return stored;
  const browser = (navigator.language || "en").slice(0, 2).toLowerCase();
  return isLocaleCode(browser) ? browser : DEFAULT_LOCALE;
}

/** Read the palette currently applied to the document root. */
function currentTheme(): Theme {
  return document.documentElement.dataset.theme === "midnight" ? "midnight" : "paper";
}

/** Keep the browser chrome theme-color in step with the active palette. */
function syncThemeMeta(theme: Theme): void {
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.setAttribute("content", THEME_COLORS[theme]);
}

/** Render the complete VoiceRT landing page with client-side state. */
export default function VoiceRtPage(): JSX.Element {
  const [localeCode, setLocaleCode] = useState<LocaleCode>(DEFAULT_LOCALE);
  const locale = getLocale(localeCode);

  useEffect(() => {
    const detected = detectLocale();
    if (detected !== DEFAULT_LOCALE) setLocaleCode(detected);
  }, []);

  useEffect(() => {
    document.documentElement.lang = locale.htmlLang;
    const taglineA = translate(locale, "hero.taglineA");
    const taglineB = translate(locale, "hero.taglineB");
    const title = `VoiceRT — ${taglineA} ${taglineB}`;
    document.title = title;
    // Next re-applies the static metadata title during hydration; assert the
    // localized title on the next frame so a stored locale wins.
    const frame = window.requestAnimationFrame(() => {
      document.title = title;
    });
    return () => window.cancelAnimationFrame(frame);
  }, [locale]);

  useEffect(() => {
    syncThemeMeta(currentTheme());
  }, []);

  const t = useCallback<Translate>(
    (key) => translate(locale, key),
    [locale]
  );

  const handleLocaleSelect = useCallback((code: LocaleCode): void => {
    writeStored(STORE_LANG, code);
    setLocaleCode(code);
  }, []);

  const handleToggleTheme = useCallback((): void => {
    const next: Theme = currentTheme() === "paper" ? "midnight" : "paper";
    document.documentElement.dataset.theme = next;
    writeStored(STORE_THEME, next);
    syncThemeMeta(next);
  }, []);

  return (
    <>
      <SiteHeader
        t={t}
        localeCode={localeCode}
        onLocaleSelect={handleLocaleSelect}
        onToggleTheme={handleToggleTheme}
      />
      <main>
        <FeatureReel t={t} />
      </main>
    </>
  );
}
