/**
 * Connection UI: desktop pairs a phone through a one-time QR or manual
 * code, while mobile scans that QR (or enters an address + code) and
 * stores the PC bridge. Settings reuses a compact launcher variant.
 *
 * Contract: talks to the bridge pair endpoints through api/client and
 * reports the resulting bridge URL through `onConnected`. No storage.
 */
import QRCode from "qrcode";
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
import type { JSX } from "solid-js";
import {
  clearConnection,
  connectWithPair,
  createPair,
  isMobile,
  normalizeBridge,
  pairWithCode,
  parsePairLink,
  setAPI,
  setToken,
  type PairInfo,
} from "../api/client.js";
import { Icon } from "./Icon.js";
import { QrScanner } from "./QrScanner.js";

/** Manual address + pairing-code form shared by desktop and mobile. */
function ManualPairForm(props: { onConnected: (url: string) => void }): JSX.Element {
  const [addr, setAddr] = createSignal("");
  const [code, setCode] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

  /** Pair with either a pasted pair link or an address plus one-time code. */
  async function submit(): Promise<void> {
    const pasted = parsePairLink(addr());
    if (pasted && !code().trim()) {
      setBusy(true);
      setNote("Pairing…");
      try {
        const r = await connectWithPair(addr());
        if (r.kind === "ok" && r.bridge) {
          setNote("Connected.");
          props.onConnected(r.bridge);
        } else {
          setNote(r.message ?? "pairing failed");
        }
      } finally {
        setBusy(false);
      }
      return;
    }
    setBusy(true);
    setNote("Pairing…");
    try {
      const r = await pairWithCode(addr(), code());
      if (r.kind === "ok" && r.bridge) {
        setNote("Connected.");
        props.onConnected(r.bridge);
      } else {
        setNote(r.message ?? "pairing failed");
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <div class="space-y-2">
      <input
        type="text"
        value={addr()}
        onInput={(e) => setAddr(e.currentTarget.value)}
        placeholder="PC address: 192.168.1.20:8004"
        aria-label="PC address or pairing link"
        spellcheck={false}
        autocomplete="off"
        class="w-full rounded-lg bg-white/[0.03] px-3 py-2 font-mono text-xs text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
      />
      <div class="flex items-center gap-2">
        <input
          type="text"
          value={code()}
          onInput={(e) => setCode(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void submit();
          }}
          placeholder="Code: ABCD-EFGH"
          aria-label="Pairing code"
          spellcheck={false}
          autocomplete="off"
          class="min-w-0 flex-1 rounded-lg bg-white/[0.03] px-3 py-2 font-mono text-xs uppercase tracking-wider text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
        />
        <button type="button" disabled={busy()} onClick={() => void submit()} class="bp-btn shrink-0 px-3 py-2">
          {busy() ? "Pairing…" : "Connect"}
        </button>
      </div>
      <Show when={note()}>
        <p class="min-h-4 text-[11px] text-white/55">{note()}</p>
      </Show>
    </div>
  );
}

/** Mobile connection card: scan a desktop QR or pair manually. */
function MobileConnect(props: { bridge: string; connected: boolean; onConnected: (url: string) => void }): JSX.Element {
  const [scanning, setScanning] = createSignal(false);
  const [manual, setManual] = createSignal(false);
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

  /** Submit a scanned QR payload and report the paired bridge. */
  async function onScan(text: string): Promise<void> {
    setScanning(false);
    setBusy(true);
    setNote("Pairing…");
    try {
      const r = await connectWithPair(text);
      if (r.kind === "ok" && r.bridge) {
        setNote("Connected.");
        props.onConnected(r.bridge);
      } else {
        setNote(r.message ?? "pairing failed");
      }
    } finally {
      setBusy(false);
    }
  }

  /** Forget the saved PC bridge and return to standalone chat. */
  function disconnect(): void {
    clearConnection();
    setNote("Disconnected.");
    props.onConnected("");
  }

  return (
    <div class="space-y-3">
      <Show when={props.bridge}>
        <div
          class={`flex flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2 ring-1 ${
            props.connected
              ? "bg-emerald-500/10 ring-emerald-400/25"
              : "bg-amber-400/10 ring-amber-300/25"
          }`}
        >
          <div class="min-w-0">
            <p class={`text-[10px] uppercase tracking-widest ${props.connected ? "text-emerald-200/70" : "text-amber-200/75"}`}>
              {props.connected ? "Connected PC" : "Saved PC · offline"}
            </p>
            <p class={`truncate font-mono text-[11px] ${props.connected ? "text-emerald-100/90" : "text-amber-100/85"}`}>
              {props.bridge}
            </p>
          </div>
          <button type="button" onClick={disconnect} class="bp-btn">
            Disconnect
          </button>
        </div>
      </Show>

      <button
        type="button"
        disabled={busy()}
        onClick={() => {
          setNote("");
          setScanning(true);
        }}
        class="flex w-full items-center justify-center gap-2 rounded-xl bg-sky-400/90 px-4 py-2.5 text-xs font-semibold text-slate-950 shadow-lg shadow-sky-500/15 transition active:scale-[0.99] disabled:opacity-50"
      >
        <Icon name="qr-code" class="h-4 w-4" />
        {busy() ? "Pairing…" : "Scan QR code"}
      </button>

      <div class="flex items-center gap-2">
        <span class="h-px flex-1 bg-white/10" />
        <span class="text-[10px] uppercase tracking-widest text-white/30">or</span>
        <span class="h-px flex-1 bg-white/10" />
      </div>

      <button
        type="button"
        onClick={() => setManual((v) => !v)}
        class="w-full rounded-lg bg-white/[0.03] px-3 py-2 text-[11px] text-white/70 ring-1 ring-white/10 transition hover:bg-white/[0.06] hover:text-white"
      >
        {manual() ? "Hide manual pairing" : "Enter address + pairing code"}
      </button>
      <Show when={manual()}>
        <ManualPairForm
          onConnected={(u) => {
            setManual(false);
            props.onConnected(u);
          }}
        />
      </Show>

      <Show when={note()}>
        <p class="min-h-4 text-center text-[11px] text-white/60">{note()}</p>
      </Show>

      <Show when={scanning()}>
        <QrScanner onResult={(text) => void onScan(text)} onClose={() => setScanning(false)} />
      </Show>
    </div>
  );
}

/** Desktop pairing block; renders full ritual or a compact settings card body. */
function DesktopPair(props: {
  bridge: string;
  connected: boolean;
  onConnected: (url: string) => void;
  compact?: boolean;
}): JSX.Element {
  const [info, setInfo] = createSignal<PairInfo | null>(null);
  const [qr, setQr] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const [expiresAt, setExpiresAt] = createSignal(0);
  const [tick, setTick] = createSignal(Date.now());
  const [manual, setManual] = createSignal(false);
  let timer = 0;

  const remaining = () => Math.max(0, Math.ceil((expiresAt() - tick()) / 1000));
  const hasCode = () => !!qr() && remaining() > 0;
  const expired = () => !hasCode() && remaining() === 0 && !!info();
  const statusText = () =>
    hasCode()
      ? `Code active · expires in ${clock()}`
      : expired()
        ? "Code expired"
        : busy()
          ? "Creating code…"
          : "No active code";

  /** Ask the bridge for a fresh one-time pairing code and QR image. */
  async function generate(): Promise<void> {
    setBusy(true);
    setNote("");
    try {
      const r = await createPair();
      if (r.kind !== "ok" || !r.link) {
        setInfo(null);
        setQr("");
        setNote(r.message ?? "could not create a pairing code");
        return;
      }
      setInfo(r);
      setExpiresAt(Date.now() + (r.expires_in ?? 300) * 1000);
      setTick(Date.now());
      setQr(
        await QRCode.toDataURL(r.link, {
          width: 320,
          margin: 1,
          errorCorrectionLevel: "M",
          color: { dark: "#0b1020", light: "#ffffff" },
        }),
      );
    } catch {
      setNote("can't reach the local backend — start VoiceRT or run python -m src.server --host 0.0.0.0");
    } finally {
      setBusy(false);
    }
  }

  /** Copy the pairing link or explain that the clipboard was blocked. */
  async function copyLink(): Promise<void> {
    const link = info()?.link;
    if (!link) return;
    try {
      await navigator.clipboard.writeText(link);
      setNote("Pairing link copied.");
    } catch {
      setNote("copy blocked — copy it from the field above");
    }
  }

  /** Reset the stored bridge so this client talks to its own local backend. */
  function useLocal(): void {
    clearConnection();
    setAPI("http://127.0.0.1:8004");
    setToken("");
    props.onConnected("http://127.0.0.1:8004");
  }

  function clock(): string {
    const s = remaining();
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }

  onMount(() => {
    timer = window.setInterval(() => setTick(Date.now()), 1000);
    void generate();
  });
  onCleanup(() => window.clearInterval(timer));

  const linkRow = () => (
    <div class="flex w-full items-center gap-1.5">
      <input
        type="text"
        readonly
        value={info()?.link ?? ""}
        aria-label="Pairing link"
        onFocus={(e) => e.currentTarget.select()}
        class="bp-field min-w-0 flex-1 px-2.5 py-2 font-mono text-[10px]"
      />
      <button type="button" onClick={() => void copyLink()} class="bp-btn shrink-0 px-2.5 py-2">
        Copy
      </button>
    </div>
  );

  const offlineWarning = () => (
    <Show when={!props.connected}>
      <p class="bp-warn">
        Local backend unreachable at <span class="font-mono">{props.bridge || "127.0.0.1:8004"}</span>. On the PC run{" "}
        <span class="font-mono">python -m src.server --host 0.0.0.0</span>.
      </p>
    </Show>
  );

  const statusRow = () => (
    <div class="flex flex-wrap items-center justify-between gap-2">
      <span class="bp-status">
        <span class={`bp-dot ${hasCode() ? "bp-dot-on" : expired() ? "bp-dot-warn" : ""}`} />
        {statusText()}
      </span>
      <button type="button" disabled={busy()} onClick={() => void generate()} class="bp-btn">
        {busy() ? "Generating…" : "New code"}
      </button>
    </div>
  );

  const fallbackText = () =>
    busy()
      ? "Creating pairing code…"
      : expired()
        ? "Code expired — generate a new one."
        : note() || "No pairing code yet.";

  if (props.compact) {
    return (
      <div class="space-y-3">
        {statusRow()}
        <div class="grid gap-4 sm:grid-cols-[196px_minmax(0,1fr)] sm:items-center">
          <div class="flex justify-center sm:justify-start">
            <Show
              when={hasCode()}
              fallback={
                <div class="pair-qr-frame flex h-[196px] w-[196px] items-center justify-center p-5">
                  <p class="text-center text-[10.5px] leading-relaxed text-slate-500">{fallbackText()}</p>
                </div>
              }
            >
              <div class="pair-qr-frame">
                <img
                  src={qr()}
                  alt="VoiceRT pairing QR code"
                  class="block h-[176px] w-[176px] rounded-md"
                  draggable={false}
                />
              </div>
            </Show>
          </div>
          <div class="min-w-0 space-y-2.5">
            <Show when={hasCode()}>
              <div>
                <p class="bp-label">Pairing code</p>
                <p class="pair-code mt-1.5">{info()?.display ?? info()?.token}</p>
              </div>
              <div>
                <div class="mb-1.5 flex items-baseline justify-between gap-2">
                  <span class="bp-label">Pairing link</span>
                  <span class="bp-caption">One use · 5 min</span>
                </div>
                {linkRow()}
              </div>
              <p class="text-[10px] leading-relaxed text-white/40">
                Scan with VoiceRT on your phone on the same Wi-Fi.
              </p>
            </Show>
            <Show when={note()}>
              <p class="text-[10.5px] leading-relaxed text-white/55">{note()}</p>
            </Show>
          </div>
        </div>
        {offlineWarning()}
      </div>
    );
  }

  return (
    <div class="space-y-4">
      {statusRow()}
      <div class="grid gap-5 md:grid-cols-[minmax(0,1fr)_248px] md:items-start">
        <div class="order-2 space-y-4 md:order-1">
          <ol class="space-y-3.5">
            <li class="pair-step flex gap-3">
              <span class="pair-step-n">1</span>
              <div class="min-w-0 pt-0.5">
                <p class="text-[11px] leading-tight text-white/85">Open VoiceRT on your phone</p>
                <p class="mt-1 text-[10px] leading-relaxed text-white/40">
                  Keep it on the same Wi-Fi network as this PC.
                </p>
              </div>
            </li>
            <li class="pair-step flex gap-3">
              <span class="pair-step-n">2</span>
              <div class="min-w-0 pt-0.5">
                <p class="text-[11px] leading-tight text-white/85">Scan this code</p>
                <p class="mt-1 text-[10px] leading-relaxed text-white/40">
                  Tap Scan QR code under Connection, then point the camera here.
                </p>
              </div>
            </li>
            <li class="pair-step flex gap-3">
              <span class="pair-step-n">3</span>
              <div class="min-w-0 pt-0.5">
                <p class="text-[11px] leading-tight text-white/85">Chat with this PC's models</p>
                <p class="mt-1 text-[10px] leading-relaxed text-white/40">
                  Voice, tools and local weights stay on this machine.
                </p>
              </div>
            </li>
          </ol>

          <div class="bp-card p-3">
            <div class="mb-2 flex items-baseline justify-between gap-2">
              <span class="bp-label">Pairing link</span>
              <span class="bp-caption">One use · 5 min</span>
            </div>
            {linkRow()}
          </div>

          <Show when={note()}>
            <p class="text-[10.5px] leading-relaxed text-white/55">{note()}</p>
          </Show>

          <div class="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-white/10 pt-3">
            <button
              type="button"
              onClick={() => setManual((v) => !v)}
              aria-expanded={manual()}
              class="bp-link"
            >
              {manual() ? "Hide manual pairing" : "Connect to another PC"}
            </button>
            <Show when={normalizeBridge(props.bridge) !== "http://127.0.0.1:8004" || !props.connected}>
              <button type="button" onClick={useLocal} class="bp-link">
                Use local backend
              </button>
            </Show>
          </div>
        </div>

        <div class="order-1 flex flex-col items-center md:order-2">
          <Show
            when={hasCode()}
            fallback={
              <div class="pair-qr-frame flex h-[232px] w-[232px] items-center justify-center p-6">
                <p class="text-center text-[10.5px] leading-relaxed text-slate-500">{fallbackText()}</p>
              </div>
            }
          >
            <div class="pair-qr-frame">
              <img
                src={qr()}
                alt="VoiceRT pairing QR code"
                class="block h-[212px] w-[212px] rounded-md"
                draggable={false}
              />
            </div>
            <p class="pair-code mt-4 text-center">{info()?.display ?? info()?.token}</p>
            <p class="mt-1.5 text-center text-[10px] text-white/40">Scan with VoiceRT on your phone</p>
          </Show>
        </div>
      </div>

      {offlineWarning()}

      <Show when={manual()}>
        <div class="bp-card p-3">
          <ManualPairForm onConnected={(u) => props.onConnected(u)} />
        </div>
      </Show>
    </div>
  );
}

/** Compact desktop connection card body used inside the Settings panel. */
function DesktopSettingsConnection(props: {
  bridge: string;
  connected: boolean;
  onConnected: (url: string) => void;
}): JSX.Element {
  const [pairOpen, setPairOpen] = createSignal(false);
  const [manual, setManual] = createSignal(false);
  const canUseLocal = () => normalizeBridge(props.bridge) !== "http://127.0.0.1:8004" || !props.connected;
  const bridgeLabel = () => normalizeBridge(props.bridge);

  /** Reset the stored bridge so this client talks to its own local backend. */
  function useLocal(): void {
    clearConnection();
    setAPI("http://127.0.0.1:8004");
    setToken("");
    props.onConnected("http://127.0.0.1:8004");
  }

  return (
    <div class="space-y-3">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <span class="bp-status">
          <span class={`bp-dot ${props.connected ? "bp-dot-on" : "bp-dot-warn"}`} />
          {props.connected ? "Backend online" : "Backend offline"}
        </span>
        <span class="min-w-0 max-w-full truncate font-mono text-[10px] text-white/35" title={bridgeLabel()}>
          {bridgeLabel()}
        </span>
      </div>

      <div class="flex flex-wrap items-center gap-2">
        <button
          type="button"
          aria-expanded={pairOpen()}
          onClick={() => setPairOpen((v) => !v)}
          class="bp-btn inline-flex items-center gap-1.5"
        >
          <Icon name="qr-code" class="h-3.5 w-3.5" />
          {pairOpen() ? "Hide pairing code" : "Pair a phone"}
        </button>
        <button
          type="button"
          aria-expanded={manual()}
          onClick={() => setManual((v) => !v)}
          class="bp-btn"
        >
          {manual() ? "Hide manual pairing" : "Connect to another PC"}
        </button>
        <Show when={canUseLocal()}>
          <button type="button" onClick={useLocal} class="bp-link ml-auto">
            Use local backend
          </button>
        </Show>
      </div>

      <Show when={pairOpen()}>
        <div class="bp-card p-3">
          <DesktopPair
            bridge={props.bridge}
            connected={props.connected}
            onConnected={props.onConnected}
            compact
          />
        </div>
      </Show>

      <Show when={manual()}>
        <div class="bp-card p-3">
          <ManualPairForm onConnected={(u) => props.onConnected(u)} />
        </div>
      </Show>

      <Show when={!props.connected}>
        <p class="bp-warn">
          Local backend unreachable at <span class="font-mono">{props.bridge || "127.0.0.1:8004"}</span>. On the PC run{" "}
          <span class="font-mono">python -m src.server --host 0.0.0.0</span>.
        </p>
      </Show>
    </div>
  );
}

/** Picks the mobile scanner, desktop pairing ritual or settings launcher. */
export function ConnectionPanel(props: {
  bridge: string;
  connected?: boolean;
  onConnected: (url: string) => void;
  mode?: "pair" | "settings";
}): JSX.Element {
  const connected = () => props.connected ?? !!props.bridge;
  return (
    <Show
      when={isMobile()}
      fallback={
        <Show
          when={props.mode === "settings"}
          fallback={
            <DesktopPair bridge={props.bridge} connected={connected()} onConnected={props.onConnected} />
          }
        >
          <DesktopSettingsConnection
            bridge={props.bridge}
            connected={connected()}
            onConnected={props.onConnected}
          />
        </Show>
      }
    >
      <MobileConnect bridge={props.bridge} connected={connected()} onConnected={props.onConnected} />
    </Show>
  );
}
