/**
 * Shared shell for the inline bottom back panels: a quiet header with a
 * glyph, title, live meta and close control over a scrollable body.
 *
 * Contract: controlled by app.tsx (one instance per open panel); the
 * children own their content. No state or storage here.
 */
import { Show } from "solid-js";
import type { JSX } from "solid-js";
import { Icon, type IconName } from "./Icon.js";

/** Renders the panel header, divider and bounded scroll area around children. */
export function BackPanel(props: {
  icon: IconName;
  title: string;
  meta?: string;
  subtitle?: string;
  widthClass?: string;
  bodyMaxClass?: string;
  bare?: boolean;
  onClose: () => void;
  children: JSX.Element;
}): JSX.Element {
  const width = () => props.widthClass ?? "max-w-5xl";
  if (props.bare) {
    return (
      <section class="bp bp-bare" aria-label={`${props.title} panel`}>
        <button
          type="button"
          title="Close panel (Esc)"
          aria-label="Close panel"
          onClick={props.onClose}
          class="bp-close bp-bare-close"
        >
          <Icon name="x" class="h-3.5 w-3.5" />
        </button>
        <div class={`thin-scroll overflow-y-auto ${props.bodyMaxClass ?? "max-h-[48vh]"}`}>
          <div class={`bp-anim mx-auto px-4 pb-4 pt-3 ${width()}`}>{props.children}</div>
        </div>
      </section>
    );
  }
  return (
    <section class="bp" aria-label={`${props.title} panel`}>
      <header class={`mx-auto flex items-center gap-3 px-4 pb-3 pt-3 ${width()}`}>
        <span class="bp-glyph" aria-hidden="true">
          <Icon name={props.icon} class="h-4 w-4" />
        </span>
        <div class="min-w-0 flex-1">
          <div class="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
            <h2 class="bp-title">{props.title}</h2>
            <Show when={props.meta}>
              <span class="bp-meta">{props.meta}</span>
            </Show>
          </div>
          <Show when={props.subtitle}>
            <p class="bp-sub">{props.subtitle}</p>
          </Show>
        </div>
        <kbd class="bp-esc" aria-hidden="true">
          esc
        </kbd>
        <button
          type="button"
          title="Close panel (Esc)"
          aria-label="Close panel"
          onClick={props.onClose}
          class="bp-close"
        >
          <Icon name="x" class="h-3.5 w-3.5" />
        </button>
      </header>
      <div class="bp-divider" aria-hidden="true" />
      <div class={`thin-scroll overflow-y-auto ${props.bodyMaxClass ?? "max-h-[48vh]"}`}>
        <div class={`bp-anim mx-auto px-4 pb-4 pt-3 ${width()}`}>{props.children}</div>
      </div>
    </section>
  );
}
