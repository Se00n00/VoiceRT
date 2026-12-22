/*
Behaviour for the VoiceRT product page: theme switch, language picker,
preview device switch, scroll-driven feature reel, copy-to-clipboard and
header scroll state. Imported by /index.html as a module; locales live in
/assets/js/i18n/.
*/

import de from "./i18n/de.js";
import en from "./i18n/en.js";
import es from "./i18n/es.js";
import fr from "./i18n/fr.js";
import ja from "./i18n/ja.js";
import zh from "./i18n/zh.js";

const LOCALES = [
  { code: "en", htmlLang: "en", native: "English", text: en },
  { code: "es", htmlLang: "es", native: "Español", text: es },
  { code: "fr", htmlLang: "fr", native: "Français", text: fr },
  { code: "de", htmlLang: "de", native: "Deutsch", text: de },
  { code: "ja", htmlLang: "ja", native: "日本語", text: ja },
  { code: "zh", htmlLang: "zh-CN", native: "简体中文", text: zh }
];

const STORE_THEME = "voicert.site.theme";
const STORE_LANG = "voicert.site.lang";

class SiteStore {
  /** Read one localStorage key, falling back safely when storage is blocked. */
  static read(key, fallback) {
    try {
      const value = localStorage.getItem(key);
      return value === null ? fallback : value;
    } catch (error) {
      return fallback;
    }
  }

  /** Persist one localStorage key, ignoring private-mode or quota failures. */
  static write(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch (error) {
      /* Storage is optional; the page still works without persistence. */
    }
  }
}

class ThemeController {
  constructor() {
    this.root = document.documentElement;
    this.button = document.getElementById("themeToggle");
    this.meta = document.querySelector('meta[name="theme-color"]');
    this.syncMeta();
    if (this.button) {
      this.button.addEventListener("click", () => this.toggle());
    }
  }

  /** Current theme name from the document root. */
  get current() {
    return this.root.dataset.theme === "midnight" ? "midnight" : "paper";
  }

  /** Flip between the Paper and Midnight palettes and persist the choice. */
  toggle() {
    const next = this.current === "paper" ? "midnight" : "paper";
    this.root.dataset.theme = next;
    SiteStore.write(STORE_THEME, next);
    this.syncMeta();
  }

  /** Keep the browser chrome theme-color in step with the active palette. */
  syncMeta() {
    if (!this.meta) return;
    this.meta.setAttribute("content", this.current === "midnight" ? "#070B12" : "#FAFAEE");
  }
}

class LocaleController {
  constructor() {
    this.picker = document.getElementById("langPicker");
    this.button = document.getElementById("langBtn");
    this.menu = document.getElementById("langMenu");
    this.codeLabel = document.getElementById("langCode");
    this.currentCode = this.detectLocale();
    this.listeners = [];
    this.renderMenu();
    this.bindEvents();
    this.select(this.currentCode, false);
  }

  /** Pick the stored locale, else match the browser language, else English. */
  detectLocale() {
    const stored = SiteStore.read(STORE_LANG, "");
    if (LOCALES.some((locale) => locale.code === stored)) return stored;
    const browser = (navigator.language || "en").slice(0, 2).toLowerCase();
    return LOCALES.some((locale) => locale.code === browser) ? browser : "en";
  }

  /** Current locale record. */
  get locale() {
    return LOCALES.find((item) => item.code === this.currentCode) || LOCALES[0];
  }

  /** Translate a dictionary key, falling back to English then the key itself. */
  t(key) {
    const value = this.locale.text[key] ?? en[key] ?? key;
    return value;
  }

  /** Register a callback fired after the locale changes. */
  onChange(listener) {
    this.listeners.push(listener);
  }

  /** Build the language menu options once. */
  renderMenu() {
    const fragment = document.createDocumentFragment();
    for (const locale of LOCALES) {
      const item = document.createElement("li");
      item.setAttribute("role", "none");
      const option = document.createElement("button");
      option.type = "button";
      option.className = "lang-opt";
      option.setAttribute("role", "option");
      option.dataset.lang = locale.code;
      option.setAttribute("aria-selected", "false");
      const native = document.createElement("span");
      native.className = "lang-native";
      native.textContent = locale.native;
      const code = document.createElement("span");
      code.className = "lang-code";
      code.textContent = locale.code.toUpperCase();
      option.append(native, code);
      option.addEventListener("click", () => {
        this.select(locale.code, true);
        this.closeMenu();
        this.button.focus();
      });
      item.appendChild(option);
      fragment.appendChild(item);
    }
    this.menu.appendChild(fragment);
  }

  /** Wire open/close, outside click, escape and arrow-key navigation. */
  bindEvents() {
    this.button.addEventListener("click", () => {
      if (this.picker.classList.contains("is-open")) this.closeMenu();
      else this.openMenu();
    });
    document.addEventListener("click", (event) => {
      if (!this.picker.contains(event.target)) this.closeMenu();
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && this.picker.classList.contains("is-open")) {
        this.closeMenu();
        this.button.focus();
      }
    });
    this.menu.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowDown" && event.key !== "ArrowUp") return;
      event.preventDefault();
      const options = Array.from(this.menu.querySelectorAll(".lang-opt"));
      const index = options.indexOf(document.activeElement);
      const delta = event.key === "ArrowDown" ? 1 : -1;
      const next = options[(index + delta + options.length) % options.length];
      next.focus();
    });
  }

  /** Open the language listbox. */
  openMenu() {
    this.picker.classList.add("is-open");
    this.button.setAttribute("aria-expanded", "true");
  }

  /** Close the language listbox. */
  closeMenu() {
    this.picker.classList.remove("is-open");
    this.button.setAttribute("aria-expanded", "false");
  }

  /** Apply a locale: translate DOM, persist and notify listeners. */
  select(code, persist) {
    const locale = LOCALES.find((item) => item.code === code) || LOCALES[0];
    this.currentCode = locale.code;
    if (persist) SiteStore.write(STORE_LANG, locale.code);
    document.documentElement.lang = locale.htmlLang;
    this.codeLabel.textContent = locale.code.toUpperCase();
    this.translateTree();
    this.menu.querySelectorAll(".lang-opt").forEach((option) => {
      option.setAttribute("aria-selected", option.dataset.lang === locale.code ? "true" : "false");
    });
    document.title = `VoiceRT — ${this.t("hero.taglineA")} ${this.t("hero.taglineB")}`;
    this.listeners.forEach((listener) => listener());
  }

  /** Fill every data-i18n text node and data-i18n-aria label. */
  translateTree() {
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      node.textContent = this.t(node.dataset.i18n);
    });
    document.querySelectorAll("[data-i18n-aria]").forEach((node) => {
      node.setAttribute("aria-label", this.t(node.dataset.i18nAria));
    });
  }
}

class DeviceController {
  constructor(translate) {
    this.device = document.getElementById("device");
    this.caption = document.getElementById("deviceCaption");
    this.buttons = Array.from(document.querySelectorAll("[data-device-btn]"));
    this.query = window.matchMedia("(max-width: 760px)");
    this.translate = translate;
    this.buttons.forEach((button) => {
      button.addEventListener("click", () => this.set(button.dataset.deviceBtn));
    });
    this.set(this.query.matches ? "mobile" : "desktop");
  }

  /** Switch the in-reel interface preview between desktop and mobile frames. */
  set(device) {
    this.device.dataset.device = device;
    this.buttons.forEach((button) => {
      const active = button.dataset.deviceBtn === device;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });
    this.syncLabel();
  }

  /** Refresh the localized caption under the device. */
  syncLabel() {
    if (!this.caption) return;
    const device = this.device.dataset.device === "mobile" ? "mobile" : "desktop";
    this.caption.textContent = this.translate(`reel.${device}`);
  }
}

class FeatureReel {
  constructor() {
    this.track = document.getElementById("reel");
    this.sticky = document.getElementById("reelSticky");
    this.slides = Array.from(document.querySelectorAll(".copy-slide"));
    this.scenes = Array.from(document.querySelectorAll(".scene"));
    this.steps = Array.from(document.querySelectorAll(".reel-step"));
    this.count = document.getElementById("reelCount");
    this.fill = document.getElementById("reelProgressFill");
    this.reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    this.activeIndex = -1;
    this.ticking = false;
    this.steps.forEach((step) => {
      step.addEventListener("click", () => this.goTo(Number(step.dataset.step)));
    });
    window.addEventListener("scroll", () => this.requestSync(), { passive: true });
    window.addEventListener("resize", () => this.requestSync());
    this.sync();
  }

  /** Throttle scroll updates to one layout read per animation frame. */
  requestSync() {
    if (this.ticking) return;
    this.ticking = true;
    window.requestAnimationFrame(() => {
      this.ticking = false;
      this.sync();
    });
  }

  /** Map scroll progress through the tall track to the active feature. */
  sync() {
    const travel = this.track.offsetHeight - this.sticky.offsetHeight;
    const scrolled = Math.min(Math.max(-this.track.getBoundingClientRect().top, 0), travel);
    const progress = travel > 0 ? scrolled / travel : 0;
    const index = Math.min(this.slides.length - 1, Math.floor(progress * this.slides.length));
    if (index !== this.activeIndex) this.setActive(index);
    this.fill.style.width = `${Math.round(progress * 100)}%`;
  }

  /** Move the active copy slide, animation scene, count and step marker. */
  setActive(index) {
    this.activeIndex = index;
    this.slides.forEach((slide, i) => slide.classList.toggle("is-active", i === index));
    this.scenes.forEach((scene, i) => {
      scene.classList.remove("is-active");
      if (i === index) {
        void scene.offsetWidth;
        scene.classList.add("is-active");
      }
    });
    this.steps.forEach((step, i) => {
      const active = i === index;
      step.classList.toggle("is-active", active);
      if (active) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    });
    const total = String(this.slides.length).padStart(2, "0");
    this.count.textContent = `${String(index + 1).padStart(2, "0")} / ${total}`;
  }

  /** Scroll the reel to the middle of a selected feature segment. */
  goTo(index) {
    const travel = this.track.offsetHeight - this.sticky.offsetHeight;
    const top = this.track.getBoundingClientRect().top + window.scrollY;
    const target = top + travel * ((index + 0.5) / this.slides.length);
    window.scrollTo({ top: target, behavior: this.reduceMotion.matches ? "auto" : "smooth" });
  }
}

class CopyCommand {
  constructor(translate) {
    this.button = document.getElementById("copySource");
    this.label = document.getElementById("copySourceLabel");
    this.source = document.getElementById("sourceCommands");
    this.translate = translate;
    this.resetTimer = 0;
    this.button.addEventListener("click", () => {
      void this.copy();
    });
  }

  /** Copy the command block and flash a localized confirmation label. */
  async copy() {
    const text = (this.source.textContent || "").trim();
    const ok = await this.copyText(text);
    if (!ok) return;
    this.button.classList.add("is-copied");
    this.label.textContent = this.translate("dl.sourceCopied");
    window.clearTimeout(this.resetTimer);
    this.resetTimer = window.setTimeout(() => {
      this.button.classList.remove("is-copied");
      this.label.textContent = this.translate("dl.sourceCopy");
    }, 1700);
  }

  /** Clipboard API first, hidden textarea fallback for non-secure origins. */
  async copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (error) {
      /* Fall through to the legacy copy path. */
    }
    try {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.top = "0";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(area);
      return ok;
    } catch (error) {
      return false;
    }
  }
}

class HeaderState {
  constructor() {
    this.header = document.querySelector(".site-header");
    const sync = () => this.header.classList.toggle("is-scrolled", window.scrollY > 12);
    window.addEventListener("scroll", sync, { passive: true });
    sync();
  }
}

class VoiceRtSite {
  constructor() {
    this.locale = new LocaleController();
    this.theme = new ThemeController();
    this.device = new DeviceController((key) => this.locale.t(key));
    this.reel = new FeatureReel();
    this.copy = new CopyCommand((key) => this.locale.t(key));
    this.header = new HeaderState();
    this.locale.onChange(() => this.device.syncLabel());
  }
}

new VoiceRtSite();
