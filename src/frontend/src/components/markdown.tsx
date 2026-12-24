/**
 * Safe markdown renderer for chat bubbles (Solid JSX, no innerHTML).
 *
 * Contract: parses headings, paragraphs, lists, quotes, tables, links, inline
 * emphasis/code and ```fenced``` code blocks (through CodeBlockView).
 * Used by Hero.tsx for agent/user replies.
 */
import { For, Index, createMemo } from "solid-js";
import type { JSX } from "solid-js";
import { openUrl } from "@tauri-apps/plugin-opener";
import { CodeBlockView } from "./code-block.js";

type Align = "left" | "center" | "right";
type ListItem = { text: string; children: Block[] };
type Block =
  | { type: "heading"; level: number; text: string }
  | { type: "paragraph"; text: string }
  | { type: "list"; ordered: boolean; items: ListItem[] }
  | { type: "quote"; blocks: Block[] }
  | { type: "code"; language: string; code: string }
  | { type: "hr" }
  | { type: "table"; header: string[]; rows: string[][]; align: Align[] };
type Segment = { type: "text"; text: string } | { type: "code"; language: string; code: string };

const LIST_RE = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
const HEADING_RE = /^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$/;
const HR_RE = /^\s{0,3}([-*_])(?:\s*\1){2,}\s*$/;
const QUOTE_RE = /^\s{0,3}>/;
const INLINE_SOURCE =
  "(`[^`\\n]+`|\\*\\*\\*[^*\\n]+\\*\\*\\*|\\*\\*[^*\\n]+\\*\\*|~~[^~\\n]+?~~|\\[[^\\]\\n]+\\]\\([^)\\s]+\\)|\\*[^*\\n]+\\*|https?://[^\\s<)]+)";

/** Split ```fenced``` code blocks out of raw markdown. */
function splitFences(text: string): Segment[] {
  const out: Segment[] = [];
  const re = /```([^\n`]*)\n?([\s\S]*?)```/g;
  let last = 0;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) out.push({ type: "text", text: text.slice(last, match.index) });
    out.push({
      type: "code",
      language: (match[1] ?? "").trim().toLowerCase() || "text",
      code: (match[2] ?? "").replace(/\n$/, ""),
    });
    last = match.index + match[0].length;
  }
  if (last < text.length) out.push({ type: "text", text: text.slice(last) });
  return out;
}

/** Parse one list line into indentation, ordered flag and item text. */
function matchList(line: string): { indent: number; ordered: boolean; text: string } | null {
  const match = LIST_RE.exec(line);
  if (!match) return null;
  return {
    indent: match[1]?.length ?? 0,
    ordered: /\d/.test(match[2] ?? ""),
    text: match[3] ?? "",
  };
}

/** Parse a contiguous markdown list, recursing into indented children. */
function parseListLines(lines: string[], start: number, indent: number, ordered: boolean): { block: Block; next: number } {
  const items: ListItem[] = [];
  let index = start;
  while (index < lines.length) {
    const line = lines[index] ?? "";
    if (!line.trim()) break;
    const item = matchList(line);
    if (!item) {
      const prev = items[items.length - 1];
      if (prev && /^\s{2,}/.test(line)) {
        prev.text += `\n${line.trim()}`;
        index++;
        continue;
      }
      break;
    }
    if (item.indent > indent) {
      const prev = items[items.length - 1];
      if (!prev) break;
      const nested = parseListLines(lines, index, item.indent, item.ordered);
      prev.children.push(nested.block);
      index = nested.next;
      continue;
    }
    if (item.indent < indent || item.ordered !== ordered) break;
    items.push({ text: item.text, children: [] });
    index++;
  }
  return { block: { type: "list", ordered, items }, next: index };
}

/** Split a markdown table row into trimmed cells. */
function splitRow(line: string): string[] {
  let row = line.trim();
  if (row.startsWith("|")) row = row.slice(1);
  if (row.endsWith("|")) row = row.slice(0, -1);
  return row.split("|").map((cell) => cell.trim());
}

/** Parse a GFM separator row into per-column alignments, or null. */
function alignments(line: string): Align[] | null {
  if (!line.includes("-")) return null;
  const cells = splitRow(line);
  if (cells.length === 0) return null;
  const out: Align[] = [];
  for (const cell of cells) {
    if (!/^:?-{2,}:?$/.test(cell)) return null;
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    out.push(left && right ? "center" : right ? "right" : "left");
  }
  return out;
}

/** Whether lines at index start a pipe table (header + separator). */
function isTableHeader(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  const next = lines[index + 1] ?? "";
  return line.includes("|") && next.includes("|") && alignments(next) !== null;
}

/** Parse a pipe table into header, rows and alignments. */
function parseTableLines(lines: string[], start: number): { block: Block; next: number } {
  const header = splitRow(lines[start] ?? "");
  const align = alignments(lines[start + 1] ?? "") ?? [];
  const rows: string[][] = [];
  let index = start + 2;
  while (index < lines.length) {
    const line = lines[index] ?? "";
    if (!line.trim() || !line.includes("|")) break;
    rows.push(splitRow(line));
    index++;
  }
  return { block: { type: "table", header, rows, align }, next: index };
}

/** Whether a line begins a non-paragraph block. */
function startsBlock(lines: string[], index: number): boolean {
  const line = lines[index] ?? "";
  return HEADING_RE.test(line) || HR_RE.test(line) || QUOTE_RE.test(line) || LIST_RE.test(line) || isTableHeader(lines, index);
}

/** Parse markdown text into block tokens. */
function parseBlocks(text: string): Block[] {
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const blocks: Block[] = [];
  let index = 0;
  while (index < lines.length) {
    const line = lines[index] ?? "";
    if (!line.trim()) {
      index++;
      continue;
    }
    const heading = HEADING_RE.exec(line);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1]?.length ?? 1, text: heading[2] ?? "" });
      index++;
      continue;
    }
    if (HR_RE.test(line)) {
      blocks.push({ type: "hr" });
      index++;
      continue;
    }
    if (QUOTE_RE.test(line)) {
      const quote: string[] = [];
      while (index < lines.length && QUOTE_RE.test(lines[index] ?? "")) {
        quote.push((lines[index] ?? "").replace(/^\s{0,3}>\s?/, ""));
        index++;
      }
      blocks.push({ type: "quote", blocks: parseBlocks(quote.join("\n")) });
      continue;
    }
    const listItem = matchList(line);
    if (listItem) {
      const parsed = parseListLines(lines, index, listItem.indent, listItem.ordered);
      blocks.push(parsed.block);
      index = parsed.next;
      continue;
    }
    if (isTableHeader(lines, index)) {
      const parsed = parseTableLines(lines, index);
      blocks.push(parsed.block);
      index = parsed.next;
      continue;
    }
    const paragraph = [line];
    index++;
    while (index < lines.length) {
      const next = lines[index] ?? "";
      if (!next.trim() || startsBlock(lines, index)) break;
      paragraph.push(next);
      index++;
    }
    blocks.push({ type: "paragraph", text: paragraph.join("\n").trim() });
  }
  return blocks;
}

/** Allow only safe markdown link targets. */
function safeUrl(raw: string): string | null {
  const url = raw.trim();
  return /^(https?:\/\/|mailto:)/i.test(url) ? url : null;
}

/** Open external markdown links in the OS browser. */
function MarkdownLink(props: { href: string; children: JSX.Element }): JSX.Element {
  const onClick = (event: MouseEvent): void => {
    event.preventDefault();
    if ("__TAURI_INTERNALS__" in window) {
      void openUrl(props.href);
      return;
    }
    window.open(props.href, "_blank", "noopener,noreferrer");
  };
  return (
    <a class="md-link" href={props.href} target="_blank" rel="noopener noreferrer" onClick={onClick}>
      {props.children}
    </a>
  );
}

/** Render inline markdown tokens (code, emphasis, links, bare URLs). */
function renderInline(text: string, prefix = "i"): JSX.Element[] {
  const re = new RegExp(INLINE_SOURCE, "g");
  const out: JSX.Element[] = [];
  let last = 0;
  let count = 0;
  let match: RegExpExecArray | null;
  while ((match = re.exec(text)) !== null) {
    if (match.index > last) out.push(text.slice(last, match.index));
    const token = match[0];
    const key = `${prefix}-${count++}`;
    if (token.startsWith("`")) {
      out.push(<code class="md-code">{token.slice(1, -1)}</code>);
    } else if (token.startsWith("***")) {
      out.push(
        <strong>
          <em>{renderInline(token.slice(3, -3), key)}</em>
        </strong>,
      );
    } else if (token.startsWith("**")) {
      out.push(<strong>{renderInline(token.slice(2, -2), key)}</strong>);
    } else if (token.startsWith("~~")) {
      out.push(<del>{token.slice(2, -2)}</del>);
    } else if (token.startsWith("[")) {
      const link = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(token);
      const href = link ? safeUrl(link[2] ?? "") : null;
      if (link && href) {
        out.push(
          <MarkdownLink href={href}>
            <span>{renderInline(link[1] ?? "", key)}</span>
          </MarkdownLink>,
        );
      } else {
        out.push(token);
      }
    } else if (/^https?:\/\//.test(token)) {
      out.push(
        <MarkdownLink href={token}>
          <span>{token}</span>
        </MarkdownLink>,
      );
    } else if (token.startsWith("*")) {
      out.push(<em>{renderInline(token.slice(1, -1), key)}</em>);
    } else {
      out.push(token);
    }
    last = match.index + token.length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** Render inline text preserving hard line breaks. */
function InlineLines(props: { text: string }): JSX.Element {
  const lines = createMemo(() => props.text.split("\n"));
  return (
    <For each={lines()}>
      {(line, index) => (
        <>
          {index() > 0 ? <br /> : null}
          {renderInline(line)}
        </>
      )}
    </For>
  );
}

/** Render one table block with column alignments. */
function TableBlock(props: { block: Extract<Block, { type: "table" }> }): JSX.Element {
  return (
    <div class="md-table-wrap">
      <table class="md-table">
        <thead>
          <tr>
            <Index each={props.block.header}>
              {(cell, index) => (
                <th style={{ "text-align": props.block.align[index] ?? "left" }}>{renderInline(cell())}</th>
              )}
            </Index>
          </tr>
        </thead>
        <tbody>
          <For each={props.block.rows}>
            {(row) => (
              <tr>
                <Index each={row}>
                  {(cell, index) => (
                    <td style={{ "text-align": props.block.align[index] ?? "left" }}>{renderInline(cell())}</td>
                  )}
                </Index>
              </tr>
            )}
          </For>
        </tbody>
      </table>
    </div>
  );
}

/** Render one list item including any nested list blocks. */
function ListItemView(props: { item: ListItem }): JSX.Element {
  return (
    <li>
      <InlineLines text={props.item.text} />
      <For each={props.item.children}>{(child) => <BlockView block={child} />}</For>
    </li>
  );
}

/** Render one parsed markdown block. */
function BlockView(props: { block: Block }): JSX.Element {
  const block = props.block;
  if (block.type === "heading") {
    if (block.level <= 1) return <h1>{renderInline(block.text)}</h1>;
    if (block.level === 2) return <h2>{renderInline(block.text)}</h2>;
    return <h3>{renderInline(block.text)}</h3>;
  }
  if (block.type === "paragraph") return <p><InlineLines text={block.text} /></p>;
  if (block.type === "hr") return <hr class="md-hr" />;
  if (block.type === "quote") {
    return (
      <blockquote>
        <For each={block.blocks}>{(child) => <BlockView block={child} />}</For>
      </blockquote>
    );
  }
  if (block.type === "code") {
    return (
      <div class="md-codeblock">
        <CodeBlockView language={block.language} code={block.code} />
      </div>
    );
  }
  if (block.type === "table") return <TableBlock block={block} />;
  if (block.ordered) {
    return (
      <ol class="md-list">
        <For each={block.items}>{(item) => <ListItemView item={item} />}</For>
      </ol>
    );
  }
  return (
    <ul class="md-list">
      <For each={block.items}>{(item) => <ListItemView item={item} />}</For>
    </ul>
  );
}

/** Render a full markdown reply as safe Solid JSX. */
export function Markdown(props: { text: string }): JSX.Element {
  const segments = createMemo(() => splitFences(props.text));
  return (
    <div class="md-body chat-text">
      <For each={segments()}>
        {(segment) =>
          segment.type === "code" ? (
            <div class="md-codeblock">
              <CodeBlockView language={segment.language} code={segment.code} />
            </div>
          ) : (
            <For each={parseBlocks(segment.text)}>{(block) => <BlockView block={block} />}</For>
          )
        }
      </For>
    </div>
  );
}
