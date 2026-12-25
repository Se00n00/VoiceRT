/*
Sticky product tour geometry shared by the header, overview slide and
feature reel: phase indexes, total phase count and a scroll-to-phase helper.
*/

export const FEATURE_COUNT = 6;

export const PHASE = {
  overview: 0,
  concept: 1,
  features: 2,
  showcase: 2 + FEATURE_COUNT,
  download: 3 + FEATURE_COUNT,
  source: 4 + FEATURE_COUNT
} as const;

export const PHASE_COUNT = 5 + FEATURE_COUNT;

/** Scroll the pinned reel to the middle of one phase. */
export function scrollToPhase(index: number): void {
  const track = document.querySelector<HTMLElement>(".reel-track");
  const sticky = document.querySelector<HTMLElement>(".reel-sticky");
  if (!track || !sticky) return;
  const phase = Math.min(Math.max(Math.round(index), 0), PHASE_COUNT - 1);
  const travel = track.offsetHeight - sticky.offsetHeight;
  const top = track.getBoundingClientRect().top + window.scrollY;
  const target = top + travel * ((phase + 0.5) / PHASE_COUNT);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  window.scrollTo({ top: target, behavior: reduceMotion ? "auto" : "smooth" });
}
