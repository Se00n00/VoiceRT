/**
 * Camera QR scanner for the mobile Connect screen. Streams the rear camera
 * into a canvas and decodes each frame with jsQR until a code is found.
 */
import jsQR from "jsqr";
import { Show, createSignal, onCleanup, onMount } from "solid-js";

export function QrScanner(props: { onResult: (text: string) => void; onClose: () => void }) {
  let video!: HTMLVideoElement;
  let stream: MediaStream | null = null;
  let timer = 0;
  let scanCanvas: HTMLCanvasElement | null = null;
  let stopped = false;
  const [err, setErr] = createSignal("");
  const [ready, setReady] = createSignal(false);

  function stop(): void {
    stopped = true;
    window.clearInterval(timer);
    try {
      stream?.getTracks().forEach((t) => t.stop());
    } catch {
      /* ignore */
    }
    stream = null;
  }

  function scan(): void {
    if (stopped || !video.videoWidth) return;
    const w = Math.min(640, video.videoWidth);
    const h = Math.max(1, Math.round((w / video.videoWidth) * video.videoHeight));
    if (!scanCanvas) scanCanvas = document.createElement("canvas");
    scanCanvas.width = w;
    scanCanvas.height = h;
    const ctx = scanCanvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, w, h);
    const img = ctx.getImageData(0, 0, w, h);
    const hit = jsQR(img.data, img.width, img.height, { inversionAttempts: "dontInvert" });
    if (hit?.data) {
      stop();
      props.onResult(hit.data);
    }
  }

  function close(): void {
    stop();
    props.onClose();
  }

  onMount(() => {
    void (async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
        });
        if (stopped) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        video.srcObject = stream;
        video.muted = true;
        setReady(true);
        try {
          await video.play();
        } catch {
          /* autoplay can wait for the first frame */
        }
        timer = window.setInterval(scan, 180);
      } catch (e) {
        setErr(e instanceof Error ? e.message : String(e));
      }
    })();
  });
  onCleanup(stop);

  return (
    <div
      class="fixed inset-0 z-[60] flex flex-col bg-black/95 px-4 pb-[max(1rem,env(safe-area-inset-bottom))] pt-[max(1rem,env(safe-area-inset-top))]"
      role="dialog"
      aria-label="Scan pairing QR code"
    >
      <div class="flex items-center justify-between gap-2 pb-3">
        <p class="text-[10px] uppercase tracking-widest text-white/45">Scan pairing QR</p>
        <button
          type="button"
          onClick={close}
          aria-label="Close QR scanner"
          class="flex h-8 w-8 items-center justify-center rounded-full text-white/60 transition hover:bg-white/10 hover:text-white"
        >
          <svg viewBox="0 0 16 16" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
            <path d="M4 4l8 8M12 4l-8 8" />
          </svg>
        </button>
      </div>
      <div class="relative mx-auto flex min-h-0 w-full max-w-md flex-1 items-center justify-center overflow-hidden rounded-2xl bg-black ring-1 ring-white/15">
        <video ref={video} class="h-full w-full object-cover" playsinline muted autoplay />
        <Show when={ready()}>
          <div class="pointer-events-none absolute inset-0 flex items-center justify-center">
            <div class="relative h-52 w-52 rounded-2xl ring-2 ring-emerald-300/80">
              <span class="absolute -left-1 -top-1 h-5 w-5 rounded-tl-lg border-l-2 border-t-2 border-emerald-300" />
              <span class="absolute -right-1 -top-1 h-5 w-5 rounded-tr-lg border-r-2 border-t-2 border-emerald-300" />
              <span class="absolute -bottom-1 -left-1 h-5 w-5 rounded-bl-lg border-b-2 border-l-2 border-emerald-300" />
              <span class="absolute -bottom-1 -right-1 h-5 w-5 rounded-br-lg border-b-2 border-r-2 border-emerald-300" />
            </div>
          </div>
        </Show>
        <Show when={!ready() && !err()}>
          <p class="absolute text-xs text-white/60">Requesting camera…</p>
        </Show>
        <Show when={err()}>
          <p class="absolute max-w-xs px-4 text-center text-xs text-red-200">
            Camera unavailable: {err()}. Use manual pairing below.
          </p>
        </Show>
      </div>
      <p class="mx-auto max-w-sm pt-3 text-center text-[11px] text-white/45">
        Point at the QR code shown in VoiceRT on your PC (Settings → Pair phone). The code works
        once and expires in 5 minutes.
      </p>
    </div>
  );
}
