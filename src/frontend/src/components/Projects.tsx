/**
 * Projects: named groups of chats persisted beside recents in localStorage.
 * Renders the creation/management strip below the composer; used by app.tsx.
 */
import { For, Show, createSignal, type JSX } from "solid-js";

/** One chat grouped under a project. */
export type ProjectSession = { id: string; name: string; ts: number };

/** A named chat group with its member sessions. */
export type Project = { id: string; name: string; ts: number; sessions: ProjectSession[] };

/** localStorage persistence plus pure project-list transforms. */
export class ProjectStore {
  static readonly KEY = "voicert.projects";
  static readonly ACTIVE_KEY = "voicert.project.active";

  /** Fresh project id (same shape as session ids). */
  static newId(): string {
    return `prj_${Math.random().toString(16).slice(2, 10)}`;
  }

  /** Load projects, dropping malformed rows and capping the list. */
  static load(): Project[] {
    try {
      const raw = JSON.parse(localStorage.getItem(ProjectStore.KEY) ?? "[]") as unknown;
      if (!Array.isArray(raw)) return [];
      return raw
        .filter((p): p is Project => typeof (p as Project)?.id === "string" && typeof (p as Project)?.name === "string")
        .map((p) => ({
          id: p.id,
          name: p.name,
          ts: typeof p.ts === "number" ? p.ts : Date.now(),
          sessions: Array.isArray(p.sessions)
            ? p.sessions
                .filter((s) => typeof s?.id === "string" && typeof s?.name === "string")
                .slice(0, 200)
            : [],
        }))
        .slice(0, 50);
    } catch {
      return [];
    }
  }

  /** Persist the full project list. */
  static save(list: Project[]): void {
    try {
      localStorage.setItem(ProjectStore.KEY, JSON.stringify(list));
    } catch {
      /* storage full or blocked — keep the in-memory list */
    }
  }

  /** Restore the last active project id. */
  static loadActive(): string | null {
    try {
      return localStorage.getItem(ProjectStore.ACTIVE_KEY);
    } catch {
      return null;
    }
  }

  /** Remember (or clear) the active project id. */
  static saveActive(id: string | null): void {
    try {
      if (id) localStorage.setItem(ProjectStore.ACTIVE_KEY, id);
      else localStorage.removeItem(ProjectStore.ACTIVE_KEY);
    } catch {
      /* ignore */
    }
  }

  /** Refresh a session name inside every project that holds it. */
  static touch(list: Project[], sessionId: string, name: string): Project[] {
    let changed = false;
    const next = list.map((p) => {
      if (!p.sessions.some((s) => s.id === sessionId)) return p;
      changed = true;
      return {
        ...p,
        sessions: p.sessions.map((s) => (s.id === sessionId ? { ...s, name, ts: Date.now() } : s)),
      };
    });
    return changed ? next : list;
  }

  /** Add (or refresh) one session under a project. */
  static assign(list: Project[], projectId: string, session: ProjectSession): Project[] {
    return list.map((p) => {
      if (p.id !== projectId) return p;
      const exists = p.sessions.some((s) => s.id === session.id);
      const sessions = exists
        ? p.sessions.map((s) => (s.id === session.id ? session : s))
        : [session, ...p.sessions];
      return { ...p, sessions: sessions.slice(0, 200) };
    });
  }

  /** Drop one session from a project without touching the session itself. */
  static removeSession(list: Project[], projectId: string, sessionId: string): Project[] {
    return list.map((p) =>
      p.id === projectId ? { ...p, sessions: p.sessions.filter((s) => s.id !== sessionId) } : p,
    );
  }
}

/** Small folder glyph used by the bar and its chips. */
function FolderIcon(props: { cls?: string }): JSX.Element {
  return (
    <svg
      viewBox="0 0 20 20"
      class={props.cls ?? "h-3.5 w-3.5"}
      fill="none"
      stroke="currentColor"
      stroke-width="1.7"
      stroke-linecap="round"
      stroke-linejoin="round"
      aria-hidden="true"
    >
      <path d="M2.5 5.5h5l1.5 2h8.5v8h-15z" />
    </svg>
  );
}

/** Short local timestamp for a session row. */
function dateLabel(ts: number): string {
  const d = new Date(ts);
  return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
}

/** Project strip below the composer: create, open, rename, delete, and
    assign chats. Open state lives here; storage lives in ProjectStore. */
export function ProjectBar(props: {
  projects: Project[];
  activeId: string | null;
  current: { id: string; name: string };
  onSelect: (id: string | null) => void;
  onCreate: (name: string) => void;
  onRename: (id: string, name: string) => void;
  onDelete: (id: string) => void;
  onAddCurrent: (id: string) => void;
  onRemoveSession: (projectId: string, sessionId: string) => void;
  onOpenSession: (id: string) => void;
}): JSX.Element {
  const [creating, setCreating] = createSignal(false);
  const [draft, setDraft] = createSignal("");
  const [openId, setOpenId] = createSignal<string | null>(null);
  const [renaming, setRenaming] = createSignal(false);
  const [renameDraft, setRenameDraft] = createSignal("");
  const [confirmDelete, setConfirmDelete] = createSignal(false);

  /** Toggle one project's management popover, resetting edit states. */
  function toggleOpen(id: string): void {
    setOpenId((v) => (v === id ? null : id));
    setRenaming(false);
    setConfirmDelete(false);
  }

  /** Create a project from the inline name field. */
  function submitCreate(e: Event): void {
    e.preventDefault();
    const name = draft().trim();
    if (!name) return;
    props.onCreate(name);
    setDraft("");
    setCreating(false);
  }

  /** Commit an inline rename for the open project. */
  function submitRename(e: Event, id: string): void {
    e.preventDefault();
    const name = renameDraft().trim();
    if (!name) return;
    props.onRename(id, name);
    setRenaming(false);
  }

  /** Whether a project already holds the current chat. */
  function holdsCurrent(p: Project): boolean {
    return p.sessions.some((s) => s.id === props.current.id);
  }

  return (
    <div class="relative mt-2 flex flex-wrap items-center gap-1.5 px-0.5 text-white/60">
      <span class="flex shrink-0 items-center gap-1 pr-0.5 text-[10px] uppercase tracking-widest text-white/35">
        <FolderIcon cls="h-3 w-3" />
        Projects
      </span>

      <For each={props.projects}>
        {(p) => (
          <div class="relative shrink-0">
            <button
              title={`${p.name} — manage project`}
              aria-label={`Manage project ${p.name}`}
              onClick={() => toggleOpen(p.id)}
              class={`flex h-6 items-center gap-1.5 rounded-full px-2.5 text-[11px] ring-1 transition ${
                props.activeId === p.id
                  ? "bg-white/15 text-white ring-white/25"
                  : "bg-black/30 text-white/60 ring-white/10 hover:bg-white/10 hover:text-white"
              }`}
            >
              <FolderIcon cls="h-3.5 w-3.5" />
              <span class="max-w-32 truncate">{p.name}</span>
              <span class="font-mono text-[10px] text-white/35">{p.sessions.length}</span>
              <Show when={props.activeId === p.id}>
                <span class="h-1.5 w-1.5 rounded-full bg-emerald-400" title="New chats land here" />
              </Show>
            </button>

            <Show when={openId() === p.id}>
              <div class="absolute bottom-full left-0 z-40 mb-2 w-72 overflow-hidden rounded-2xl bg-[#1c1d24] shadow-2xl ring-1 ring-white/15">
                <div class="flex items-center justify-between gap-2 px-3 pb-1 pt-2.5">
                  <p class="truncate text-[10px] uppercase tracking-widest text-white/40">{p.name}</p>
                  <button
                    onClick={() => props.onSelect(props.activeId === p.id ? null : p.id)}
                    class={`shrink-0 rounded-lg px-2 py-0.5 text-[10px] transition ${
                      props.activeId === p.id
                        ? "bg-emerald-400/15 text-emerald-200 ring-1 ring-emerald-300/30"
                        : "bg-white/10 text-white/65 hover:bg-white/20"
                    }`}
                  >
                    {props.activeId === p.id ? "Active" : "Set active"}
                  </button>
                </div>

                <Show
                  when={p.sessions.length > 0}
                  fallback={
                    <p class="px-3 pb-2 text-[11px] text-white/35">
                      No chats yet — send a message or add the current one.
                    </p>
                  }
                >
                  <div class="thin-scroll max-h-48 overflow-y-auto p-1">
                    <For each={p.sessions}>
                      {(s) => (
                        <div class="group flex items-center gap-0.5">
                          <button
                            onClick={() => {
                              setOpenId(null);
                              props.onOpenSession(s.id);
                            }}
                            class={`flex min-w-0 flex-1 flex-col gap-0.5 rounded-xl px-2.5 py-1.5 text-left transition hover:bg-white/10 ${
                              s.id === props.current.id ? "bg-white/10" : ""
                            }`}
                          >
                            <span class="truncate text-xs text-white/85">{s.name}</span>
                            <span class="truncate font-mono text-[10px] text-white/35">
                              {s.id} · {dateLabel(s.ts)}
                            </span>
                          </button>
                          <button
                            title="Remove chat from project"
                            aria-label={`Remove ${s.name} from project`}
                            onClick={() => props.onRemoveSession(p.id, s.id)}
                            class="flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-white/30 opacity-0 transition hover:bg-white/10 hover:text-white group-hover:opacity-100"
                          >
                            <svg viewBox="0 0 16 16" class="h-3 w-3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
                              <path d="M4 4l8 8M12 4l-8 8" />
                            </svg>
                          </button>
                        </div>
                      )}
                    </For>
                  </div>
                </Show>

                <Show
                  when={renaming()}
                  fallback={
                    <div class="flex flex-wrap items-center gap-1 border-t border-white/10 p-1.5">
                      <button
                        onClick={() => props.onAddCurrent(p.id)}
                        disabled={holdsCurrent(p)}
                        class="rounded-lg bg-white/10 px-2 py-1 text-[11px] text-white/70 transition hover:bg-white/20 hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {holdsCurrent(p) ? "Current chat added" : "+ Add current chat"}
                      </button>
                      <button
                        onClick={() => {
                          setRenameDraft(p.name);
                          setRenaming(true);
                          setConfirmDelete(false);
                        }}
                        class="rounded-lg px-2 py-1 text-[11px] text-white/55 transition hover:bg-white/10 hover:text-white"
                      >
                        Rename
                      </button>
                      <button
                        onClick={() => {
                          if (!confirmDelete()) {
                            setConfirmDelete(true);
                            return;
                          }
                          setOpenId(null);
                          props.onDelete(p.id);
                        }}
                        class={`ml-auto rounded-lg px-2 py-1 text-[11px] transition ${
                          confirmDelete()
                            ? "bg-red-500/90 text-white hover:bg-red-500"
                            : "text-red-300/70 hover:bg-red-500/15 hover:text-red-200"
                        }`}
                      >
                        {confirmDelete() ? "Confirm delete" : "Delete"}
                      </button>
                    </div>
                  }
                >
                  <form
                    onSubmit={(e) => submitRename(e, p.id)}
                    class="flex items-center gap-1 border-t border-white/10 p-1.5"
                  >
                    <input
                      autofocus
                      value={renameDraft()}
                      onInput={(e) => setRenameDraft(e.currentTarget.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Escape") {
                          e.preventDefault();
                          setRenaming(false);
                        }
                      }}
                      placeholder="Project name"
                      class="h-7 min-w-0 flex-1 rounded-lg bg-black/40 px-2.5 text-xs text-white outline-none ring-1 ring-white/15 placeholder:text-white/30"
                    />
                    <button
                      type="submit"
                      class="rounded-lg bg-white/10 px-2 py-1 text-[11px] text-white/75 transition hover:bg-white/20 hover:text-white"
                    >
                      Save
                    </button>
                    <button
                      type="button"
                      onClick={() => setRenaming(false)}
                      class="rounded-lg px-2 py-1 text-[11px] text-white/50 transition hover:bg-white/10 hover:text-white"
                    >
                      Cancel
                    </button>
                  </form>
                </Show>
              </div>
            </Show>
          </div>
        )}
      </For>

      <Show
        when={creating()}
        fallback={
          <button
            title="Create a project"
            aria-label="Create a project"
            onClick={() => {
              setDraft("");
              setCreating(true);
            }}
            class="flex h-6 shrink-0 items-center gap-1 rounded-full border border-dashed border-white/20 px-2.5 text-[11px] text-white/50 transition hover:border-white/35 hover:text-white"
          >
            <svg viewBox="0 0 16 16" class="h-3 w-3" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round">
              <path d="M8 3.5v9M3.5 8h9" />
            </svg>
            New project
          </button>
        }
      >
        <form onSubmit={submitCreate} class="flex h-6 shrink-0 items-center gap-1">
          <input
            autofocus
            value={draft()}
            onInput={(e) => setDraft(e.currentTarget.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                setCreating(false);
                setDraft("");
              }
            }}
            placeholder="Project name"
            class="h-6 w-40 rounded-full bg-black/50 px-2.5 text-[11px] text-white outline-none ring-1 ring-white/20 placeholder:text-white/30"
          />
          <button
            type="submit"
            class="h-6 rounded-full bg-white/10 px-2.5 text-[11px] text-white/75 transition hover:bg-white/20 hover:text-white"
          >
            Add
          </button>
        </form>
      </Show>

      <Show when={openId() !== null}>
        <button
          aria-hidden="true"
          tabIndex={-1}
          onClick={() => setOpenId(null)}
          class="fixed inset-0 z-30 cursor-default bg-transparent"
        />
      </Show>
    </div>
  );
}
