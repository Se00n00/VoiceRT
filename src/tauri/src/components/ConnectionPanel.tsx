/**
 * Connection UI: desktop shows a one-time QR to pair a phone; mobile scans
 * that QR (or takes an address + pairing code) and stores the PC connection.
 */
import QRCode from "qrcode";
import { For, Show, createSignal, onCleanup, onMount } from "solid-js";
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
import { QrScanner } from "./QrScanner.js";

function ManualPairForm(props: { onConnected: (url: string) => void }) {
  const [addr, setAddr] = createSignal("");
  const [code, setCode] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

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
        class="w-full rounded-xl bg-white/[0.03] px-3 py-2 font-mono text-xs text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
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
          class="min-w-0 flex-1 rounded-xl bg-white/[0.03] px-3 py-2 font-mono text-xs uppercase tracking-wider text-white/85 placeholder:text-white/30 ring-1 ring-white/10 outline-none focus:ring-white/25"
        />
        <button
          type="button"
          disabled={busy()}
          onClick={() => void submit()}
          class="rounded-lg bg-white/10 px-3 py-2 text-[11px] text-white/85 ring-1 ring-white/15 transition hover:bg-white/15 disabled:opacity-50"
        >
          {busy() ? "Pairing…" : "Connect"}
        </button>
      </div>
      <Show when={note()}>
        <p class="min-h-4 text-[11px] text-white/55">{note()}</p>
      </Show>
    </div>
  );
}

function MobileConnect(props: { bridge: string; connected: boolean; onConnected: (url: string) => void }) {
  const [scanning, setScanning] = createSignal(false);
  const [manual, setManual] = createSignal(false);
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);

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
          <button
            type="button"
            onClick={disconnect}
            class="rounded-lg bg-white/[0.06] px-2.5 py-1 text-[11px] text-white/70 ring-1 ring-white/10 transition hover:bg-white/10 hover:text-white"
          >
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
        class="flex w-full items-center justify-center gap-2 rounded-2xl bg-sky-400/90 px-4 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-sky-500/20 transition active:scale-[0.99] disabled:opacity-50"
      >
        <svg viewBox="0 0 20 20" class="h-4 w-4" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M3 7V4h3M17 7V4h-3M3 13v3h3M17 13v3h-3M3 10h14" />
        </svg>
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
        class="w-full rounded-xl bg-white/[0.04] px-3 py-2 text-[11px] text-white/70 ring-1 ring-white/10 transition hover:bg-white/[0.08] hover:text-white"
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

function DesktopPair(props: { bridge: string; connected: boolean; onConnected: (url: string) => void }) {
  const [info, setInfo] = createSignal<PairInfo | null>(null);
  const [qr, setQr] = createSignal("");
  const [note, setNote] = createSignal("");
  const [busy, setBusy] = createSignal(false);
  const [expiresAt, setExpiresAt] = createSignal(0);
  const [tick, setTick] = createSignal(Date.now());
  const [manual, setManual] = createSignal(false);
  let timer = 0;

  const remaining = () => Math.max(0, Math.ceil((expiresAt() - tick()) / 1000));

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
          width: 280,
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

  function useLocal(): void {
    clearConnection();
    setAPI("http://127.0.0.1:8004");
    setToken("");
    props.onConnected("http://127.0.0.1:8004");
  }

  onMount(() => {
    timer = window.setInterval(() => setTick(Date.now()), 1000);
    void generate();
  });
  onCleanup(() => window.clearInterval(timer));

  return (
    <div class="space-y-3">
      <div class="rounded-2xl bg-white/[0.03] p-3 ring-1 ring-white/10">
        <div class="flex items-start justify-between gap-2">
          <div>
            <p class="text-xs font-medium text-white/85">Pair a phone</p>
            <p class="mt-0.5 text-[11px] text-white/45">
              Scan this QR in VoiceRT on your phone. Same Wi-Fi, one use, expires in 5 min.
            </p>
          </div>
          <button
            type="button"
            disabled={busy()}
            onClick={() => void generate()}
            class="shrink-0 rounded-lg bg-white/10 px-2.5 py-1 text-[11px] text-white/80 ring-1 ring-white/15 transition hover:bg-white/15 disabled:opacity-50"
          >
            {busy() ? "…" : "New code"}
          </button>
        </div>

        <Show
          when={qr() && remaining() > 0}
          fallback={
            <div class="mt-3 flex min-h-44 items-center justify-center rounded-xl bg-black/30 px-4 text-center text-[11px] text-white/45">
              {busy()
                ? "Creating pairing code…"
                : remaining() === 0 && info()
                  ? "Code expired — tap New code."
                  : note() || "No pairing code yet."}
            </div>
          }
        >
          <div class="mt-3 flex flex-col items-center gap-2">
            <img
              src={qr()}
              alt="VoiceRT pairing QR code"
              class="h-48 w-48 rounded-xl bg-white p-2 shadow-xl"
              draggable={false}
            />
            <p class="font-mono text-sm tracking-[0.2em] text-white/90">{info()?.display ?? info()?.token}</p>
            <p class="text-[10px] text-white/40">
              expires in {String(Math.floor(remaining() / 60)).padStart(2, "0")}:
              {String(remaining() % 60).padStart(2, "0")}
            </p>
            <div class="flex w-full items-center gap-1.5">
              <input
                type="text"
                readonly
                value={info()?.link ?? ""}
                aria-label="Pairing link"
                onFocus={(e) => e.currentTarget.select()}
                class="min-w-0 flex-1 rounded-lg bg-black/30 px-2 py-1.5 font-mono text-[10px] text-white/50 ring-1 ring-white/10 outline-none"
              />
              <button
                type="button"
                onClick={() => void copyLink()}
                class="shrink-0 rounded-lg bg-white/10 px-2.5 py-1.5 text-[11px] text-white/75 ring-1 ring-white/15 transition hover:bg-white/15"
              >
                Copy
              </button>
            </div>
          </div>
        </Show>

        <Show when={note() && qr() && remaining() > 0}>
          <p class="mt-2 text-center text-[11px] text-white/55">{note()}</p>
        </Show>
      </div>

      <Show when={!props.connected}>
        <p class="text-[11px] text-amber-200/75">
          Local backend unreachable at <span class="font-mono">{props.bridge || "127.0.0.1:8004"}</span>.
          On the PC run <span class="font-mono">python -m src.server --host 0.0.0.0</span>.
        </p>
      </Show>

      <div class="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={() => setManual((v) => !v)}
          class="text-[11px] text-white/45 underline decoration-white/20 underline-offset-2 hover:text-white/75"
        >
          {manual() ? "Hide" : "Connect this client to another PC"}
        </button>
        <Show when={normalizeBridge(props.bridge) !== "http://127.0.0.1:8004" || !props.connected}>
          <button
            type="button"
            onClick={useLocal}
            class="text-[11px] text-white/45 underline decoration-white/20 underline-offset-2 hover:text-white/75"
          >
            Use local backend
          </button>
        </Show>
      </div>
      <Show when={manual()}>
        <ManualPairForm onConnected={(u) => props.onConnected(u)} />
      </Show>
    </div>
  );
}

export function ConnectionPanel(props: {
  bridge: string;
  connected?: boolean;
  onConnected: (url: string) => void;
}) {
  const connected = () => props.connected ?? !!props.bridge;
  return (
    <Show
      when={isMobile()}
      fallback={<DesktopPair bridge={props.bridge} connected={connected()} onConnected={props.onConnected} />}
    >
      <MobileConnect bridge={props.bridge} connected={connected()} onConnected={props.onConnected} />
    </Show>
  );
}
