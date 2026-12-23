/*
Animated in-device scenes for the VoiceRT feature reel: voice loop, agent
harness, policy gate, memory, models and everywhere. Each scene activates by
class so CSS restarts its keyframes when the reel advances.
*/

import type { CSSProperties, JSX } from "react";
import type { Translate } from "@/lib/i18n";

interface ReelScenesProps {
  t: Translate;
  activeIndex: number;
}

interface SceneProps {
  t: Translate;
  active: boolean;
}

const WAVE_BARS = [
  ["30%", "-.10s"],
  ["52%", "-.35s"],
  ["74%", "-.60s"],
  ["46%", "-.20s"],
  ["90%", "-.45s"],
  ["60%", "-.70s"],
  ["100%", "-.15s"],
  ["68%", "-.55s"],
  ["84%", "-.30s"],
  ["42%", "-.65s"],
  ["66%", "-.05s"],
  ["96%", "-.40s"],
  ["56%", "-.75s"],
  ["78%", "-.25s"],
  ["38%", "-.50s"],
  ["64%", "-.85s"],
  ["88%", "-.12s"],
  ["48%", "-.42s"],
  ["70%", "-.67s"],
  ["34%", "-.27s"]
] as const;

const PROVIDERS = [
  "OpenCode",
  "Copilot",
  "Groq",
  "Gemini",
  "Anthropic",
  "OpenAI",
  "OpenRouter",
  "DeepSeek",
  "Custom"
];

const COCKPIT_METRICS = [
  { label: "TTFA", width: "68%", value: "551 ms" },
  { label: "VRAM", width: "48%", value: "3.0 GB" },
  { label: "CTX", width: "36%", value: "34 %" }
];

const COCKPIT_TOOLS = ["mic", "chat", "WebRTC", "sessions"];

/** Build a typed inline-style object containing CSS custom properties. */
function cssVars(values: Record<string, string>): CSSProperties {
  return values as CSSProperties;
}

/** Combine the shared scene class with its active state. */
function sceneClass(name: string, active: boolean): string {
  return `scene scene-${name}${active ? " is-active" : ""}`;
}

/** Render the active-state class for a scene at a given reel index. */
function activeAt(index: number, activeIndex: number): boolean {
  return index === activeIndex;
}

function SceneVoice({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("voice", active)} data-scene={0}>
      <div className="sc-top">
        <span className="sc-dot"></span>
        <span className="sc-tag mono">{t("s1.status")}</span>
        <span className="sc-chip mono">TTFA 551 ms</span>
      </div>
      <div className="voice-wrap">
        <div className="orb" aria-hidden="true">
          <span className="orb-ring"></span>
          <span className="orb-core"></span>
        </div>
        <div className="wave" aria-hidden="true">
          {WAVE_BARS.map(([height, delay], index) => (
            <i key={index} style={cssVars({ "--h": height, "--d": delay })}></i>
          ))}
        </div>
      </div>
      <div className="chat-line user">
        <span className="mono">YOU</span>
        <p>{t("s1.user")}</p>
      </div>
      <div className="chat-line bot">
        <span className="mono">VoiceRT</span>
        <p>{t("s1.reply")}</p>
      </div>
      <div className="sc-foot mono">
        <span>{t("s1.voice")}</span>
        <span>VAD → WHISPER → QWEN → KOKORO</span>
      </div>
    </div>
  );
}

function SceneAgent({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("agent", active)} data-scene={1}>
      <div className="sc-top">
        <span className="sc-dot"></span>
        <span className="sc-tag mono">{t("s2.plan")}</span>
        <span className="sc-chip mono">28 TOOLS</span>
      </div>
      <div className="agent-grid">
        <div className="plan-col">
          <div className="plan-step">
            <span className="ps-num mono">01</span>
            <span className="ps-text">{t("s2.step1")}</span>
            <em className="mono">ShellUse</em>
          </div>
          <div className="plan-step">
            <span className="ps-num mono">02</span>
            <span className="ps-text">{t("s2.step2")}</span>
            <em className="mono">ShellUse</em>
          </div>
          <div className="plan-step">
            <span className="ps-num mono">03</span>
            <span className="ps-text">{t("s2.step3")}</span>
            <em className="mono">BrowserUse</em>
          </div>
          <div className="plan-scan" aria-hidden="true">
            <i></i>
          </div>
        </div>
        <div className="spec-col">
          <div className="spec spec-1">
            <svg className="icon" aria-hidden="true">
              <use href="#i-terminal" />
            </svg>
            <strong>{t("s2.shell")}</strong>
            <span className="mono">{t("s2.shellMeta")}</span>
          </div>
          <div className="spec spec-2 is-focus">
            <svg className="icon" aria-hidden="true">
              <use href="#i-globe" />
            </svg>
            <strong>{t("s2.browser")}</strong>
            <span className="mono">{t("s2.browserMeta")}</span>
          </div>
          <div className="spec spec-3">
            <svg className="icon" aria-hidden="true">
              <use href="#i-cursor" />
            </svg>
            <strong>{t("s2.computer")}</strong>
            <span className="mono">{t("s2.computerMeta")}</span>
          </div>
        </div>
      </div>
      <div className="sc-foot mono">
        <span>{t("s2.foot")}</span>
        <span>PLANNER → SPECIALIST</span>
      </div>
    </div>
  );
}

function ScenePolicy({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("policy", active)} data-scene={2}>
      <div className="sc-top">
        <span className="sc-dot warn"></span>
        <span className="sc-tag mono">{t("s3.title")}</span>
        <span className="sc-chip mono">POLICY GATE</span>
      </div>
      <div className="policy-card">
        <div className="policy-cmd mono">
          <span className="prompt">$</span> rm -rf ./build
        </div>
        <p className="policy-note">{t("s3.note")}</p>
        <div className="policy-actions">
          <span className="p-btn deny">{t("s3.deny")}</span>
          <span className="p-btn approve">{t("s3.approve")}</span>
        </div>
      </div>
      <div className="policy-blocked">
        <span className="blk-tag mono">{t("s3.blocked")}</span>
        <code className="mono">sudo rm -rf /</code>
      </div>
      <div className="sc-foot mono">
        <span>{t("s3.sandbox")}</span>
        <span>DENY · CONFIRM</span>
      </div>
    </div>
  );
}

function SceneMemory({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("memory", active)} data-scene={3}>
      <div className="sc-top">
        <span className="sc-dot"></span>
        <span className="sc-tag mono">{t("s4.title")}</span>
        <span className="sc-chip mono">{t("s4.recall")}</span>
      </div>
      <div className="mem-stack">
        <div className="mem-card m1">
          <span className="mono">{t("s4.l1")}</span>
          <strong>{t("s4.l1v")}</strong>
        </div>
        <div className="mem-card m2">
          <span className="mono">{t("s4.l2")}</span>
          <strong>{t("s4.l2v")}</strong>
        </div>
        <div className="mem-card m3">
          <span className="mono">{t("s4.l3")}</span>
          <strong>{t("s4.l3v")}</strong>
        </div>
      </div>
      <div className="mem-flow mono">
        <span>{t("s4.flow1")}</span>
        <b>→</b>
        <span>{t("s4.flow2")}</span>
        <b>→</b>
        <span>{t("s4.flow3")}</span>
      </div>
    </div>
  );
}

function SceneModels({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("models", active)} data-scene={4}>
      <div className="sc-top">
        <span className="sc-dot"></span>
        <span className="sc-tag mono">{t("s5.localTitle")}</span>
        <span className="sc-chip mono">{t("s5.swap")}</span>
      </div>
      <div className="models-grid">
        <div className="model-col local">
          <span className="m-head mono">voicert-infer</span>
          <div className="model-row">
            <strong>Qwen3-0.6B</strong>
            <span className="mono">LLM</span>
          </div>
          <div className="model-row">
            <strong>Bonsai 2 27B</strong>
            <span className="mono">LLM</span>
          </div>
          <div className="model-row">
            <strong>Whisper-base</strong>
            <span className="mono">STT</span>
          </div>
          <div className="model-row">
            <strong>Kokoro-82M</strong>
            <span className="mono">TTS · 54</span>
          </div>
        </div>
        <div className="model-col cloud">
          <span className="m-head mono">{t("s5.cloudTitle")}</span>
          <div className="prov-grid mono">
            {PROVIDERS.map((provider) => (
              <span key={provider}>{provider}</span>
            ))}
          </div>
        </div>
      </div>
      <div className="sc-foot mono">
        <span>{t("s5.keychain")}</span>
        <span>LOCAL-FIRST · CLOUD-OPTIONAL</span>
      </div>
    </div>
  );
}

function SceneEverywhere({ t, active }: SceneProps): JSX.Element {
  return (
    <div className={sceneClass("everywhere", active)} data-scene={5}>
      <div className="sc-top">
        <span className="sc-dot"></span>
        <span className="sc-tag mono">{t("s6.desktop")}</span>
        <span className="sc-chip mono">:8004</span>
      </div>
      <div className="every-grid">
        <div className="mini-cockpit">
          <div className="mc-head mono">
            <span className="dot"></span>VoiceRT · localhost:8004
          </div>
          {COCKPIT_METRICS.map((metric) => (
            <div className="mc-metric" key={metric.label}>
              <span className="mono">{metric.label}</span>
              <div className="mc-bar">
                <i style={cssVars({ "--w": metric.width })}></i>
              </div>
              <strong className="mono">{metric.value}</strong>
            </div>
          ))}
          <div className="mc-tools mono">
            {COCKPIT_TOOLS.map((tool) => (
              <span key={tool}>{tool}</span>
            ))}
          </div>
        </div>
        <div className="mini-phone">
          <span className="mp-notch" aria-hidden="true"></span>
          <div className="mp-chat">
            <p className="mp-user">{t("s6.phoneUser")}</p>
            <p className="mp-bot">{t("s6.phoneChat")}</p>
          </div>
          <span className="mp-scan mono">{t("s6.pair")}</span>
        </div>
      </div>
      <div className="sc-foot mono">
        <span>{t("s6.token")}</span>
        <span>{t("s6.mobile")}</span>
      </div>
    </div>
  );
}

/** Render all six device scenes, marking the active reel step. */
export default function ReelScenes({ t, activeIndex }: ReelScenesProps): JSX.Element {
  return (
    <>
      <SceneVoice t={t} active={activeAt(0, activeIndex)} />
      <SceneAgent t={t} active={activeAt(1, activeIndex)} />
      <ScenePolicy t={t} active={activeAt(2, activeIndex)} />
      <SceneMemory t={t} active={activeAt(3, activeIndex)} />
      <SceneModels t={t} active={activeAt(4, activeIndex)} />
      <SceneEverywhere t={t} active={activeAt(5, activeIndex)} />
    </>
  );
}
