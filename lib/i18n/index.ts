/*
Locale registry and lookup helpers for the VoiceRT product page. Holds the
six dictionaries, locale metadata and the localStorage language key.
*/

import de from "./de";
import en, { type TranslationKey } from "./en";
import es from "./es";
import fr from "./fr";
import ja from "./ja";
import zh from "./zh";

export type { TranslationKey };

export type LocaleCode = "en" | "es" | "fr" | "de" | "ja" | "zh";

export type Translate = (key: TranslationKey) => string;

export interface LocaleRecord {
  code: LocaleCode;
  htmlLang: string;
  native: string;
  text: Record<TranslationKey, string>;
}

export const STORE_LANG = "voicert.site.lang";

export const DEFAULT_LOCALE: LocaleCode = "en";

export const LOCALES: readonly LocaleRecord[] = [
  { code: "en", htmlLang: "en", native: "English", text: en },
  { code: "es", htmlLang: "es", native: "Español", text: es },
  { code: "fr", htmlLang: "fr", native: "Français", text: fr },
  { code: "de", htmlLang: "de", native: "Deutsch", text: de },
  { code: "ja", htmlLang: "ja", native: "日本語", text: ja },
  { code: "zh", htmlLang: "zh-CN", native: "简体中文", text: zh }
];

/** Narrow an arbitrary string to a supported locale code. */
export function isLocaleCode(value: string): value is LocaleCode {
  return LOCALES.some((locale) => locale.code === value);
}

/** Resolve a locale record, falling back to English for unknown codes. */
export function getLocale(code: LocaleCode): LocaleRecord {
  return LOCALES.find((locale) => locale.code === code) ?? LOCALES[0];
}

/** Translate one key through the active locale, then English, then the key. */
export function translate(locale: LocaleRecord, key: TranslationKey): string {
  return locale.text[key] ?? en[key] ?? key;
}
