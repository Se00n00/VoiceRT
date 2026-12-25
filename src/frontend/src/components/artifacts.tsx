/**
 * Rich chat citations and attachments: inline video/image/audio/CSV/text file
 * cards plus website link cards, extracted from agent replies and user
 * attachments.
 *
 * Contract: pure presentation + bounded metadata fetches through api/files.
 * Also owns the plain-text <attachments> context block embedded in user turns
 * so history reloads restore attachment cards and the agent sees real paths.
 */
import { For, Show, createEffect, createMemo, createSignal, onCleanup } from "solid-js";
import type { JSX } from "solid-js";
import { openUrl } from "@tauri-apps/plugin-opener";
import {
  fetchFileMeta,
  fileRawUrl,
  type ArtifactKind,
  type AttachmentRef,
  type CsvPreview,
  type FileMeta,
  type TextPreview,
} from "../api/files.js";

const META_CACHE = new Map<string, { meta: FileMeta | null; at: number }>();
const META_TTL_MS = 4000;
const META_VERSION = createSignal(0);
const ATTACH_HEAD = "<attachments>";
const ATTACH_TAIL = "</attachments>";
const ARTIFACT_EXTS = "mp4|webm|mov|mkv|m4v|png|jpe?g|gif|webp|svg|bmp|csv|tsv|md|markdown|txt|json|ya?ml|pdf|zip|tar|gz|xlsx?|docx?|pptx?|log|wav|mp3|m4a";
const PATH_RE = new RegExp(`(?:(?:~|\\.{1,2})?\\/)?(?:[\\w.@%+-]+\\/)*[\\w.@%+-]+\\.(?:${ARTIFACT_EXTS})`, "gi");
const URL_RE = /https?:\/\/[^\s<>"'`)\]]+/gi;

/** Human-readable byte size for attachment/card footers. */
export function formatBytes(size: number): string {
  const n = Math.max(0, Number(size) || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/** The backend process cwd is used when the composer cwd is root/unset. */
function baseCwd(cwd = ""): string {
  const clean = String(cwd || "").trim();
  return clean && clean !== "/" ? clean : "";
}

/** Open an external URL or local file URL through the Tauri opener. */
function openExternal(url: string): void {
  if (!url) return;
  if ("__TAURI_INTERNALS__" in window) {
    void openUrl(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}

/** Drop cached metadata/previews so edited files refresh in every card. */
export function invalidateFileMeta(): void {
  META_CACHE.clear();
  META_VERSION[1]((v) => v + 1);
}

/** Cached metadata loader shared across cards/history renders. */
async function cachedMeta(path: string, cwd: string): Promise<FileMeta | null> {
  const key = `${cwd}::${path}`;
  const hit = META_CACHE.get(key);
  if (hit && Date.now() - hit.at < META_TTL_MS) return hit.meta;
  const meta = await fetchFileMeta(path, cwd);
  META_CACHE.set(key, { meta, at: Date.now() });
  return meta;
}

/** Extract artifact paths and cited URLs from one agent reply. */
export function extractCitations(text: string): { paths: string[]; links: { url: string; title?: string }[] } {
  const raw = String(text || "");
  const titles = new Map<string, string>();
  const mdLink = /\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g;
  let m: RegExpExecArray | null;
  while ((m = mdLink.exec(raw)) !== null) {
    titles.set(m[2] ?? "", m[1] ?? "");
  }
  const links: { url: string; title?: string }[] = [];
  const seenLinks = new Set<string>();
  URL_RE.lastIndex = 0;
  const urls = new Set<string>();
  while ((m = URL_RE.exec(raw)) !== null) {
    const url = String(m[0] || "").replace(/[.,;:!?]+$/, "");
    if (!url || seenLinks.has(url)) continue;
    seenLinks.add(url);
    urls.add(url);
    links.push({ url, title: titles.get(url) });
    if (links.length >= 8) break;
  }
  const masked = raw.replace(URL_RE, (u) => " ".repeat(u.length));
  const paths: string[] = [];
  const seenPaths = new Set<string>();
  PATH_RE.lastIndex = 0;
  while ((m = PATH_RE.exec(masked)) !== null) {
    const token = String(m[0] || "").replace(/[.,;:!?]+$/, "");
    if (!token || seenPaths.has(token)) continue;
    if (/^https?:/i.test(token) || token.includes("://")) continue;
    seenPaths.add(token);
    paths.push(token);
    if (paths.length >= 10) break;
  }
  return { paths, links };
}

/** Build the agent-visible context block appended to a user turn. */
export function attachmentBlock(text: string, items: AttachmentRef[]): string {
  if (!items || items.length === 0) return text;
  const lines = items.map((a) => {
    if (a.kind === "url") return `url: ${a.url ?? ""}`;
    return `${a.kind}: ${a.path ?? a.name} (${a.mime || "file"}, ${formatBytes(a.size || 0)})`;
  });
  return `${text}\n\n${ATTACH_HEAD}\n${lines.join("\n")}\n${ATTACH_TAIL}\nAttached items are real files on disk; inspect or edit them in place with bash or python_exec (read_file is virtual).`;
}

/** Split a stored user turn back into clean text + attachment refs. */
export function parseAttachmentBlock(content: string): { text: string; attachments: AttachmentRef[] } {
  const raw = String(content || "");
  const start = raw.lastIndexOf(ATTACH_HEAD);
  const end = start >= 0 ? raw.indexOf(ATTACH_TAIL, start) : -1;
  if (start < 0 || end < 0) return { text: raw, attachments: [] };
  const text = raw.slice(0, start).trim();
  const block = raw.slice(start + ATTACH_HEAD.length, end).trim();
  const attachments: AttachmentRef[] = [];
  for (const line of block.split(/\r?\n/)) {
    const match = /^(image|video|audio|csv|text|file|url):\s*(.*)$/.exec(line.trim());
    if (!match) continue;
    const kind = match[1] as ArtifactKind;
    let rest = match[2] ?? "";
    if (kind === "url") {
      if (!rest) continue;
      let host = rest;
      try {
        host = new URL(rest).hostname.replace(/^www\./, "");
      } catch {
        /* keep raw URL */
      }
      attachments.push({ id: `url:${rest}`, kind: "url", name: host, url: rest });
      continue;
    }
    const paren = /^(.*)\s+\(([^()]*)\)$/.exec(rest);
    if (paren) rest = paren[1] ?? rest;
    const path = rest.trim();
    if (!path) continue;
    attachments.push({
      id: path,
      kind,
      name: path.split("/").pop() || path,
      path,
    });
  }
  return { text, attachments };
}

function IconArrow(): JSX.Element {
  return (
    <svg viewBox="0 0 16 16" class="h-3.5 w-3.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <path d="M5 11 11 5M6 5h5v5" />
    </svg>
  );
}

function CsvTableView(props: { preview: CsvPreview }): JSX.Element {
  return (
    <div class="artifact-csv">
      <Show when={props.preview.header.length > 0}>
        <table class="artifact-csv-table">
          <thead>
            <tr>
              <For each={props.preview.header}>{(cell) => <th>{cell}</th>}</For>
            </tr>
          </thead>
          <tbody>
            <For each={props.preview.rows}>
              {(row) => (
                <tr>
                  <For each={row}>{(cell) => <td>{cell}</td>}</For>
                </tr>
              )}
            </For>
          </tbody>
        </table>
      </Show>
      <Show when={props.preview.header.length === 0}>
        <p class="artifact-empty">CSV preview unavailable (file too large).</p>
      </Show>
      <p class="artifact-csv-meta">
        {props.preview.total_rows} row{props.preview.total_rows === 1 ? "" : "s"}
        {props.preview.truncated ? " · preview truncated" : ""}
        {props.preview.more_columns ? " · extra columns hidden" : ""}
      </p>
    </div>
  );
}

function FileCard(props: { meta: FileMeta; cwd?: string; onEditPath?: (path: string) => void }): JSX.Element {
  const url = () => fileRawUrl(props.meta.path, baseCwd(props.cwd));
  const open = () => openExternal(url());
  const textPreview = () => {
    const preview = props.meta.preview as TextPreview | undefined;
    return preview && typeof preview.text === "string" ? preview.text : "";
  };
  const csvPreview = () => {
    const preview = props.meta.preview as CsvPreview | undefined;
    return preview && Array.isArray(preview.header) ? preview : null;
  };
  return (
    <div class={`artifact-card is-${props.meta.artifact}`} data-kind={props.meta.artifact}>
      <Show when={props.meta.artifact === "image"}>
        <button type="button" class="artifact-media" onClick={open} title="Open image" aria-label={`Open ${props.meta.name}`}>
          <img src={url()} alt={props.meta.name} loading="lazy" />
        </button>
      </Show>
      <Show when={props.meta.artifact === "video"}>
        <video class="artifact-video" src={url()} controls preload="metadata" playsinline />
      </Show>
      <Show when={props.meta.artifact === "audio"}>
        <audio class="artifact-audio" src={url()} controls preload="metadata" />
      </Show>
      <Show when={props.meta.artifact === "csv" && csvPreview()}>
        {(preview) => <CsvTableView preview={preview()} />}
      </Show>
      <Show when={props.meta.artifact === "text" && textPreview()}>
        <pre class="artifact-text">{textPreview()}</pre>
      </Show>
      <div class="artifact-foot">
        <span class="artifact-kind">{props.meta.artifact}</span>
        <span class="artifact-name" title={props.meta.path}>{props.meta.name}</span>
        <span class="artifact-size">{formatBytes(props.meta.size)}</span>
        <Show when={props.onEditPath}>
          <button
            type="button"
            class="artifact-edit"
            onClick={() => props.onEditPath?.(props.meta.path)}
            title="Edit with agent"
            aria-label={`Edit ${props.meta.name} with agent`}
          >
            Edit
          </button>
        </Show>
        <button type="button" class="artifact-open" onClick={open} title="Open file" aria-label={`Open ${props.meta.name}`}>
          <IconArrow />
        </button>
      </div>
    </div>
  );
}

/** Render preview cards for cited local file paths. */
export function FileCards(props: { paths: string[]; cwd?: string; onEditPath?: (path: string) => void }): JSX.Element {
  const [metas, setMetas] = createSignal<Record<string, FileMeta | null>>({});
  let timer: number | undefined;
  createEffect(() => {
    const list = props.paths;
    const cwd = baseCwd(props.cwd);
    META_VERSION[0]();
    if (timer !== undefined) window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      for (const path of list) {
        void cachedMeta(path, cwd).then((meta) => {
          setMetas((prev) => (prev[path] === meta ? prev : { ...prev, [path]: meta }));
        });
      }
    }, 140);
  });
  onCleanup(() => {
    if (timer !== undefined) window.clearTimeout(timer);
  });
  const cards = createMemo(() =>
    props.paths.flatMap((raw) => {
      const meta = metas()[raw];
      return meta ? [{ raw, meta }] : [];
    }),
  );
  return (
    <Show when={cards().length > 0}>
      <div class="artifact-grid">
        <For each={cards()}>{(item) => <FileCard meta={item.meta} cwd={props.cwd} onEditPath={props.onEditPath} />}</For>
      </div>
    </Show>
  );
}

/** Render website citation cards. */
export function LinkCards(props: { links: { url: string; title?: string }[] }): JSX.Element {
  return (
    <Show when={props.links.length > 0}>
      <div class="artifact-links">
        <For each={props.links}>
          {(link) => {
            let host = link.url;
            try {
              host = new URL(link.url).hostname.replace(/^www\./, "");
            } catch {
              /* keep raw */
            }
            return (
              <button
                type="button"
                class="artifact-link"
                title={link.url}
                onClick={() => openExternal(link.url)}
              >
                <span class="artifact-link-badge" aria-hidden="true">{host.slice(0, 1).toUpperCase()}</span>
                <span class="artifact-link-copy">
                  <span class="artifact-link-title">{link.title || host}</span>
                  <span class="artifact-link-host">{host}</span>
                </span>
                <span class="artifact-link-arrow" aria-hidden="true"><IconArrow /></span>
              </button>
            );
          }}
        </For>
      </div>
    </Show>
  );
}

/** Render all citations (file previews + website cards) for one agent reply. */
export function CitationCards(props: { text: string; cwd?: string; onEditPath?: (path: string) => void }): JSX.Element {
  const cites = createMemo(() => extractCitations(props.text));
  return (
    <Show when={cites().paths.length > 0 || cites().links.length > 0}>
      <div class="chat-citations">
        <Show when={cites().paths.length > 0}>
          <FileCards paths={cites().paths} cwd={props.cwd} onEditPath={props.onEditPath} />
        </Show>
        <Show when={cites().links.length > 0}>
          <LinkCards links={cites().links} />
        </Show>
      </div>
    </Show>
  );
}

/** Render cards for user attachments inside the user bubble. */
export function AttachmentCards(props: { items: AttachmentRef[]; cwd?: string; onEditPath?: (path: string) => void }): JSX.Element {
  const paths = createMemo(() => props.items.filter((a) => !!a.path).map((a) => a.path!));
  const links = createMemo(() =>
    props.items.filter((a) => a.kind === "url" && !!a.url).map((a) => ({ url: a.url!, title: a.name })),
  );
  return (
    <Show when={props.items.length > 0}>
      <div class="chat-citations">
        <Show when={paths().length > 0}>
          <FileCards paths={paths()} cwd={props.cwd} onEditPath={props.onEditPath} />
        </Show>
        <Show when={links().length > 0}>
          <LinkCards links={links()} />
        </Show>
      </div>
    </Show>
  );
}
