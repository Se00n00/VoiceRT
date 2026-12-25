/**
 * Chat artifact client: upload composer attachments, resolve cited local files
 * for preview cards and build authenticated inline media URLs.
 *
 * Contract: talks only to the bridge's `/attachments` and `/files/*` routes;
 * returns plain data objects for the transcript components.
 */
import { apiFetch, getAPI, getToken } from "./client.js";

export type ArtifactKind = "image" | "video" | "audio" | "csv" | "text" | "file" | "url";

export type CsvPreview = {
  header: string[];
  rows: string[][];
  total_rows: number;
  truncated: boolean;
  more_columns: boolean;
};

export type TextPreview = { text: string };

export type FileMeta = {
  path: string;
  name: string;
  artifact: ArtifactKind;
  mime: string;
  size: number;
  preview?: CsvPreview | TextPreview;
};

export type AttachmentRef = {
  id: string;
  kind: ArtifactKind;
  name: string;
  path?: string;
  url?: string;
  size?: number;
  mime?: string;
  previewUrl?: string;
};

/** Classify a browser File before upload (fallback previews/standalone). */
export function guessArtifactKind(file: File): ArtifactKind {
  const name = String(file.name || "").toLowerCase();
  const mime = String(file.type || "").toLowerCase();
  if (mime.startsWith("image/") || /\.(png|jpe?g|gif|webp|bmp|svg)$/.test(name)) return "image";
  if (mime.startsWith("video/") || /\.(mp4|webm|mov|mkv|m4v|avi)$/.test(name)) return "video";
  if (mime.startsWith("audio/") || /\.(mp3|wav|m4a|ogg|flac)$/.test(name)) return "audio";
  if (mime === "text/csv" || /\.(csv|tsv)$/.test(name)) return "csv";
  if (mime.startsWith("text/") || /\.(md|markdown|txt|json|ya?ml|log|py|ts|tsx|js|rs)$/.test(name)) return "text";
  return "file";
}

/** Upload one raw file to the bridge attachment store. */
export async function uploadAttachment(file: File, sid: string): Promise<AttachmentRef | null> {
  if (!getAPI()) return null;
  try {
    const r = await apiFetch("/attachments", {
      method: "POST",
      headers: {
        "X-File-Name": encodeURIComponent(file.name || "file"),
        "X-Session-Id": encodeURIComponent(sid || "default"),
        "Content-Type": file.type || "application/octet-stream",
      },
      body: file,
    });
    if (!r.ok) return null;
    const data = (await r.json()) as {
      kind?: string;
      attachment?: { name: string; path: string; size: number; mime: string; kind: ArtifactKind };
    };
    const att = data.attachment;
    if (data.kind !== "ok" || !att?.path) return null;
    return {
      id: att.path,
      kind: att.kind,
      name: att.name,
      path: att.path,
      size: att.size,
      mime: att.mime,
    };
  } catch {
    return null;
  }
}

/** Resolve one cited local path to artifact metadata and preview snippets. */
export async function fetchFileMeta(path: string, cwd = ""): Promise<FileMeta | null> {
  if (!getAPI()) return null;
  try {
    const q = new URLSearchParams({ path });
    if (cwd) q.set("cwd", cwd);
    const r = await apiFetch(`/files/meta?${q.toString()}`);
    if (!r.ok) return null;
    const data = (await r.json()) as {
      kind?: string;
      path?: string;
      name?: string;
      artifact?: ArtifactKind;
      mime?: string;
      size?: number;
      preview?: CsvPreview | TextPreview;
    };
    if (data.kind !== "ok" || !data.path || !data.artifact) return null;
    return {
      path: data.path,
      name: data.name || data.path,
      artifact: data.artifact,
      mime: data.mime || "application/octet-stream",
      size: Number(data.size || 0),
      preview: data.preview,
    };
  } catch {
    return null;
  }
}

/** Absolute inline URL for one local file (adds auth token for paired peers). */
export function fileRawUrl(path: string, cwd = ""): string {
  const api = getAPI();
  if (!api) return "";
  const q = new URLSearchParams({ path });
  if (cwd) q.set("cwd", cwd);
  const token = getToken();
  if (token) q.set("token", token);
  return `${api}/files/raw?${q.toString()}`;
}
