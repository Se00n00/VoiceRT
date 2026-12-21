/**
 * First-run welcome tour shown over the app on desktop and mobile.
 *
 * Contract: controlled by app.tsx (open flag, theme/wallpaper, key state).
 * Three steps: welcome, appearance, ready. No storage here; the caller
 * persists completion and reopens the tour from Settings.
 */
import { For, Show, createEffect, createSignal } from "solid-js";
import type { JSX } from "solid-js";
import { Icon, type IconName } from "./Icon.js";
import { THEMES, WALLPAPERS, type ThemeName, type WallpaperName } from "./ThemePanel.js";

const STEP_COUNT = 3;

const FEATURES: { icon: IconName; title: string; body: string }[] = [
  { icon: "mic", title: "Talk it through", body: "Voice when your PC is paired." },
  { icon: "message-circle", title: "Or just type", body: "Standalone chat runs on OpenCode." },
  { icon: "shield-check", title: "Kept close", body: "Keys and history stay on this device." },
];

/** Visual board of app primitives: voice, chat, local privacy. */
function WelcomeBoard(): JSX.Element {
  return (
    <div class="onboarding-board" aria-hidden="true">
      <div class="onboarding-tile onboarding-voice">
        <span class="onboarding-orb">
          <Icon name="mic" class="h-4 w-4" />
        </span>
        <span class="onboarding-wave">
          <i />
          <i />
          <i />
          <i />
          <i />
        </span>
        <span class="onboarding-art-label">Voice</span>
      </div>
      <div class="onboarding-tile onboarding-chat">
        <span class="onboarding-bubble is-you">Plan my week</span>
        <span class="onboarding-bubble is-agent">Three anchors, then we fill the gaps.</span>
        <span class="onboarding-bubble is-agent is-short">Sounds good.</span>
        <span class="onboarding-art-label">Chat</span>
      </div>
      <div class="onboarding-tile onboarding-local">
        <span class="onboarding-orb">
          <Icon name="shield-check" class="h-4 w-4" />
        </span>
        <span class="onboarding-local-copy">On this device</span>
        <span class="onboarding-local-sub">keys · history</span>
        <span class="onboarding-art-label">Private</span>
      </div>
    </div>
  );
}

export function Onboarding(props: {
  mobile: boolean;
  hasKey: boolean;
  theme: ThemeName;
  wallpaper: WallpaperName;
  onTheme: (theme: ThemeName) => void;
  onWallpaper: (wallpaper: WallpaperName) => void;
  onOpenSettings: () => void;
  onDone: () => void;
}): JSX.Element {
  const [step, setStep] = createSignal(0);
  let bodyRef: HTMLDivElement | undefined;

  const themeOption = () => THEMES.find((t) => t.id === props.theme) ?? THEMES[0]!;
  const wallpaperOption = () => WALLPAPERS.find((w) => w.id === props.wallpaper) ?? WALLPAPERS[0]!;
  const nextLabel = () => (step() === 0 ? "Show me around" : step() === 1 ? "Continue" : "Start chatting");

  /** Advance one step, finishing the tour after the last one. */
  function next(): void {
    if (step() < STEP_COUNT - 1) setStep(step() + 1);
    else props.onDone();
  }

  createEffect(() => {
    step();
    if (bodyRef) bodyRef.scrollTop = 0;
  });

  return (
    <div
      class="fixed inset-0 z-[60] flex items-end justify-center bg-black/60 backdrop-blur-md sm:items-center sm:p-6"
      role="dialog"
      aria-modal="true"
      aria-labelledby="onboarding-title"
    >
      <div class="onboarding-card relative flex max-h-[100dvh] w-full flex-col overflow-hidden rounded-t-3xl bg-black/90 shadow-2xl ring-1 ring-white/15 sm:max-h-[min(760px,92dvh)] sm:max-w-4xl sm:rounded-3xl">
        <div class="flex items-center justify-between px-5 pt-[max(1rem,env(safe-area-inset-top))] sm:px-6 sm:pt-5">
          <div class="flex items-baseline gap-2.5">
            <span class="text-[11px] uppercase tracking-[0.22em] text-white/60">VoiceRT</span>
            <span class="font-mono text-[10px] text-white/30">
              {step() + 1} / {STEP_COUNT}
            </span>
          </div>
          <button
            type="button"
            onClick={props.onDone}
            class="rounded-full px-2.5 py-1 text-[11px] text-white/45 transition hover:bg-white/10 hover:text-white"
          >
            Skip
          </button>
        </div>

        <div class="mx-5 mt-3 h-1 overflow-hidden rounded-full bg-white/10 sm:mx-6">
          <div
            class="h-full rounded-full bg-sky-400 transition-[width] duration-500 ease-out"
            style={{ width: `${((step() + 1) / STEP_COUNT) * 100}%` }}
          />
        </div>

        <div ref={bodyRef} class="thin-scroll min-h-0 flex-1 overflow-y-auto px-5 pb-4 pt-5 sm:px-6 sm:pt-6">
          <Show when={step() === 0}>
            <div class="onboarding-step onboarding-grid">
              <div class="onboarding-visual">
                <WelcomeBoard />
              </div>
              <div>
                <p class="onboarding-eyebrow text-[10px] uppercase tracking-[0.2em]">Welcome</p>
                <h2 id="onboarding-title" class="onboarding-title mt-2">
                  Think out loud.
                  <br />
                  Keep the thread.
                </h2>
                <p class="onboarding-body mt-3">
                  A voice-first chat that sits beside your work. Speak when your PC is paired, or
                  type from anywhere with OpenCode.
                </p>
                <ul class="mt-5 space-y-3">
                  <For each={FEATURES}>
                    {(feature) => (
                      <li class="flex items-start gap-3">
                        <span class="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-white/10 onboarding-accent">
                          <Icon name={feature.icon} class="h-4 w-4" />
                        </span>
                        <span>
                          <span class="block text-xs text-white/85">{feature.title}</span>
                          <span class="mt-0.5 block text-[11px] leading-relaxed text-white/45">
                            {feature.body}
                          </span>
                        </span>
                      </li>
                    )}
                  </For>
                </ul>
              </div>
            </div>
          </Show>

          <Show when={step() === 1}>
            <div class="onboarding-step">
              <p class="onboarding-eyebrow text-[10px] uppercase tracking-[0.2em]">Make it yours</p>
              <h2 id="onboarding-title" class="onboarding-title mt-2">
                Choose a room you'll want to return to.
              </h2>
              <p class="onboarding-body mt-3">
                Three themes, two backdrops. Change either anytime from the palette in the bottom
                bar.
              </p>

              <p class="mt-6 text-[10px] uppercase tracking-widest text-white/40">Theme</p>
              <div class="mt-2 grid grid-cols-3 gap-2.5">
                <For each={THEMES}>
                  {(option) => (
                    <button
                      type="button"
                      aria-pressed={props.theme === option.id}
                      onClick={() => props.onTheme(option.id)}
                      class={`group relative rounded-xl p-1 text-left ring-1 transition ${
                        props.theme === option.id
                          ? "bg-black/20 ring-2 ring-sky-400/80"
                          : "ring-white/10 hover:bg-white/[0.04] hover:ring-white/25"
                      }`}
                    >
                      <span
                        class="block h-14 overflow-hidden rounded-lg ring-1 ring-black/40"
                        style={{ background: option.preview }}
                      />
                      <span class="mt-1.5 flex items-center gap-1.5 px-0.5 pb-0.5 text-[10px] text-white/70">
                        <span
                          class={`h-1.5 w-1.5 rounded-full ${
                            props.theme === option.id ? "bg-sky-300" : "bg-white/25"
                          }`}
                        />
                        <span class="truncate">{option.label}</span>
                      </span>
                      <Show when={props.theme === option.id}>
                        <span class="absolute right-2 top-2 flex h-4 w-4 items-center justify-center rounded-full bg-sky-400 text-slate-950">
                          <Icon name="check" class="h-2.5 w-2.5" />
                        </span>
                      </Show>
                    </button>
                  )}
                </For>
              </div>

              <p class="mt-5 text-[10px] uppercase tracking-widest text-white/40">Wallpaper</p>
              <div class="mt-2 grid grid-cols-2 gap-2.5">
                <For each={WALLPAPERS}>
                  {(option) => (
                    <button
                      type="button"
                      aria-pressed={props.wallpaper === option.id}
                      onClick={() => props.onWallpaper(option.id)}
                      class={`group relative rounded-xl p-1 text-left ring-1 transition ${
                        props.wallpaper === option.id
                          ? "bg-black/20 ring-2 ring-sky-400/80"
                          : "ring-white/10 hover:bg-white/[0.04] hover:ring-white/25"
                      }`}
                    >
                      <span
                        class="block h-11 overflow-hidden rounded-lg ring-1 ring-black/40"
                        style={{ background: option.preview }}
                      />
                      <span class="mt-1.5 flex items-center gap-1.5 px-0.5 pb-0.5 text-[10px] text-white/70">
                        <span
                          class={`h-1.5 w-1.5 rounded-full ${
                            props.wallpaper === option.id ? "bg-sky-300" : "bg-white/25"
                          }`}
                        />
                        <span class="truncate">{option.label}</span>
                      </span>
                      <Show when={props.wallpaper === option.id}>
                        <span class="absolute right-2 top-2 flex h-4 w-4 items-center justify-center rounded-full bg-sky-400 text-slate-950">
                          <Icon name="check" class="h-2.5 w-2.5" />
                        </span>
                      </Show>
                    </button>
                  )}
                </For>
              </div>
            </div>
          </Show>

          <Show when={step() === 2}>
            <div class="onboarding-step">
              <p class="onboarding-eyebrow text-[10px] uppercase tracking-[0.2em]">Ready when you are</p>
              <h2 id="onboarding-title" class="onboarding-title mt-2">Your desk is set.</h2>
              <p class="onboarding-body mt-3">
                Start with a question, a thought, or a half-formed idea.
              </p>

              <div class="mt-5 grid grid-cols-2 gap-2.5">
                <div class="rounded-xl bg-black/30 p-2.5 ring-1 ring-white/10">
                  <span class="text-[9px] uppercase tracking-widest text-white/40">Theme</span>
                  <span
                    class="mt-1.5 block h-10 rounded-lg ring-1 ring-black/30"
                    style={{ background: themeOption().preview }}
                  />
                  <span class="mt-1.5 block text-[11px] text-white/75">{themeOption().label}</span>
                </div>
                <div class="rounded-xl bg-black/30 p-2.5 ring-1 ring-white/10">
                  <span class="text-[9px] uppercase tracking-widest text-white/40">Wallpaper</span>
                  <span
                    class="mt-1.5 block h-10 rounded-lg ring-1 ring-black/30"
                    style={{ background: wallpaperOption().preview }}
                  />
                  <span class="mt-1.5 block text-[11px] text-white/75">
                    {wallpaperOption().label}
                  </span>
                </div>
              </div>

              <ul class="mt-5 space-y-2.5 text-[11px] leading-relaxed text-white/55">
                <li class="flex items-start gap-2.5">
                  <Icon name="arrow-right" class="onboarding-accent mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>
                    <span class="text-white/80">Enter</span> sends ·{" "}
                    <span class="text-white/80">Shift + Enter</span> adds a line
                  </span>
                </li>
                <li class="flex items-start gap-2.5">
                  <Icon name="mic" class="onboarding-accent mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>The mic appears when your PC is paired — voice stays optional.</span>
                </li>
                <li class="flex items-start gap-2.5">
                  <Icon name="palette" class="onboarding-accent mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>Replay this tour anytime from Settings.</span>
                </li>
              </ul>

              <Show when={props.mobile && !props.hasKey}>
                <div class="mt-5 rounded-2xl bg-amber-400/10 p-3.5 ring-1 ring-amber-300/25">
                  <p class="text-[11px] leading-relaxed text-amber-200/90">
                    One last thing — add your OpenCode key to chat on this device.
                  </p>
                  <button
                    type="button"
                    onClick={props.onOpenSettings}
                    class="mt-2.5 rounded-lg bg-amber-300/90 px-3 py-1.5 text-[11px] font-semibold text-amber-950 transition active:scale-[0.99]"
                  >
                    Open settings
                  </button>
                </div>
              </Show>
            </div>
          </Show>
        </div>

        <div class="flex items-center justify-between gap-3 border-t border-white/10 px-5 pb-[max(1rem,env(safe-area-inset-bottom))] pt-3 sm:px-6 sm:pb-5 sm:pt-4">
          <button
            type="button"
            disabled={step() === 0}
            onClick={() => setStep((v) => Math.max(0, v - 1))}
            class="rounded-xl px-3.5 py-2.5 text-xs text-white/60 transition hover:bg-white/10 hover:text-white disabled:pointer-events-none disabled:opacity-0"
          >
            Back
          </button>
          <button
            type="button"
            onClick={next}
            class="flex items-center gap-2 rounded-xl bg-sky-400 px-4 py-2.5 text-xs font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-300 active:scale-[0.99]"
          >
            {nextLabel()}
            <Icon name="arrow-right" class="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
