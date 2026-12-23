"""System service: liveness, model/brain legs and runtime metrics payloads.

Contract: plain dict results consumed by the system routes.
Dependencies: src.server.state, /proc + nvidia-smi, lazy torch import.
Used by: src.server.routes.system.
"""

import asyncio
import os
import socket
import time

import psutil

from .. import state
from ..state import (
    MODEL_PROFILES,
    _current_model,
    _t_boot,
    _turns,
    get_agent,
    get_brain_mode,
    switch_brain_mode,
    switch_model,
    visible_profiles,
)


def _vram() -> dict:
    """Current CUDA memory usage, zeroed when torch or CUDA is absent.

    ..
    """
    out = {"allocated_mb": 0, "reserved_mb": 0, "peak_mb": 0,
           "total_mb": 0, "name": "", "cuda": False}
    try:
        import torch as _t
    except Exception:
        return out
    try:
        if not _t.cuda.is_available():
            return out
        dev = _t.cuda.current_device()
        free, total = _t.cuda.mem_get_info(dev)
        out.update({
            "allocated_mb": round(_t.cuda.memory_allocated(dev) / 1048576),
            "reserved_mb": round(_t.cuda.memory_reserved(dev) / 1048576),
            "peak_mb": round(_t.cuda.max_memory_allocated(dev) / 1048576),
            "total_mb": round(total / 1048576),
            "name": str(_t.cuda.get_device_name(dev)),
            "cuda": True,
        })
    except Exception:
        pass
    return out


def _ram_cpu() -> dict:
    """RAM, CPU load and CPU utilisation for the active platform.

    ..
    """
    total_mb, avail_mb, percent, load, count = 0, 0, 0, [], 0
    if os.name == "nt":
        try:
            vm = psutil.virtual_memory()
            total_mb = round(vm.total / 1048576)
            avail_mb = round(vm.available / 1048576)
            used_mb = max(0, total_mb - avail_mb)
            percent = round(psutil.cpu_percent(interval=0.1))
            count = int(psutil.cpu_count() or os.cpu_count() or 0)
            return {"total_mb": total_mb, "used_mb": used_mb,
                    "available_mb": avail_mb, "percent": percent,
                    "load": load, "count": count}
        except Exception:
            pass
    try:
        count = int(os.cpu_count() or 0)
        try:
            load = [round(float(v), 2) for v in os.getloadavg()]
        except Exception:
            load = []
        meminfo: dict = {}
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        try:
                            meminfo[parts[0][:-1]] = int(parts[1])
                        except ValueError:
                            pass
        except Exception:
            pass
        if meminfo:
            total_mb = round(meminfo.get("MemTotal", 0) / 1024)
            avail_mb = round(meminfo.get("MemAvailable", meminfo.get("MemFree", 0)) / 1024)
            used_mb = max(0, total_mb - avail_mb)
        else:
            used_mb = 0

        def _cpu_times() -> list:
            """Read the first aggregate cpu line from /proc/stat.

            ..
            """
            with open("/proc/stat", encoding="utf-8") as f:
                p = f.readline().split()
            return [int(v) for v in p[1:8]]

        try:
            a = _cpu_times()
            time.sleep(0.1)
            b = _cpu_times()
            idle = (b[3] + b[4]) - (a[3] + a[4])
            total = sum(b) - sum(a)
            if total > 0:
                percent = round((1 - idle / total) * 100)
        except Exception:
            percent = 0
    except Exception:
        used_mb = 0
    return {"total_mb": total_mb, "used_mb": used_mb,
            "available_mb": avail_mb, "percent": percent,
            "load": load, "count": count}


def _gpu_util() -> int:
    """GPU utilisation percentage from nvidia-smi, or zero.

    ..
    """
    try:
        import subprocess as _sp
        out = _sp.run(["nvidia-smi", "--query-gpu=utilization.gpu",
                       "--format=csv,noheader,nounits"],
                      capture_output=True, text=True, timeout=3)
        return max(0, int(str(out.stdout or "0").split()[0]))
    except Exception:
        return 0


def _leg_labels(agent) -> dict:
    """Short model names for the four voice legs.

    ..
    """
    def _short(model: str, fallback: str) -> str:
        """Last path component of a model id, else the fallback.

        ..
        """
        try:
            s = str(model or "").strip()
            return s.split("/")[-1] if s else fallback
        except Exception:
            return fallback
    try:
        stt_model = getattr(getattr(agent, "stt", None), "config", None)
        stt_name = _short(getattr(stt_model, "model", ""), "whisper")
    except Exception:
        stt_name = "whisper"
    try:
        tts_model = getattr(getattr(agent, "tts", None), "config", None)
        tts_name = _short(getattr(tts_model, "model", ""), "kokoro")
    except Exception:
        tts_name = "kokoro"
    try:
        cur = MODEL_PROFILES.get(_current_model.get("name"), {})
        llm_name = str(cur.get("label") or cur.get("name") or "llm")
    except Exception:
        llm_name = "llm"
    return {"vad": "silero", "stt": stt_name, "llm": llm_name, "tts": tts_name}


def _health_payload() -> dict:
    """Warm state and missing legs for the metrics snapshot.

    ..
    """
    try:
        loaded = bool(state._agent is not None and getattr(state._agent, "warmed", False))
    except Exception:
        loaded = False
    try:
        missing = list(getattr(state._agent, "missing", []) or [])
    except Exception:
        missing = []
    return {"agent_loaded": loaded, "missing": missing, **state.warm_status()}


def _context_payload(agent, sid: str) -> dict:
    """Token estimate for one session against the active context window.

    ..
    """
    sid = str(sid or "").strip()
    tokens, ctx = 0, 4096
    try:
        sessions = getattr(agent, "sessions", None)
        if sessions is not None and sid:
            hist = sessions.history(sid) or []
            chars = sum(len(str(m.get("content", "") or "")) for m in hist
                        if isinstance(m, dict))
            tokens = max(0, chars // 4)
        llm_cfg = getattr(getattr(agent, "llm", None), "config", None)
        ctx = int(getattr(llm_cfg, "max_len", 0) or 4096)
    except Exception:
        pass
    pct = min(1.0, tokens / max(1, ctx))
    return {"tokens": tokens, "ctx": ctx, "pct": pct}


def _legs_payload(agent) -> dict:
    """Leg labels, active model and tool policy for the metrics snapshot.

    ..
    """
    try:
        from src.agent.tool_router import ALLOWED_OPS
        ops = sorted(set(ALLOWED_OPS))
    except Exception:
        ops = []
    try:
        cur = MODEL_PROFILES.get(_current_model.get("name"), {})
        model = {"name": str(cur.get("name", "")),
                 "label": str(cur.get("label", "")),
                 "backend": str(cur.get("backend", ""))}
    except Exception:
        model = {"name": "", "label": "", "backend": ""}
    return {"legs": _leg_labels(agent), "model": model,
            "policy": {"ops": ops, "deny": [], "confirm": ops}}


def _lan_addresses() -> list:
    """Non-loopback IPv4 addresses of this host, best effort.

    ..
    """
    out: list = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127.") and ip not in out:
                out.append(ip)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.168.1.1", 80))
            ip = str(s.getsockname()[0])
            if ip and not ip.startswith("127.") and ip not in out:
                out.append(ip)
    except OSError:
        pass
    return out


def net_info(bound_host: str = "127.0.0.1", port: int = 8004) -> dict:
    """Whether this backend listens on the LAN plus its phone-reachable URLs.

    ..
    """
    host = os.environ.get("VOICERT_BIND_HOST", bound_host)
    lan = str(host) in ("0.0.0.0", "::", "")
    return {"lan": lan, "port": port,
            "addresses": [f"http://{ip}:{port}" for ip in _lan_addresses()]}


def health() -> dict:
    """Liveness, uptime, warm state and missing legs.

    ..
    """
    return {"ok": True, "uptime_s": time.time() - _t_boot, **_health_payload()}


_OFFLINE_PACKS = {"qwen": "qwen3-0.6b", "bonsai": "bonsai-ptq1_0"}


def _installed(profile_name: str) -> bool:
    """Whether the offline weight pack backing one profile is cached.

    ..
    """
    pack_id = _OFFLINE_PACKS.get(str(profile_name or ""))
    if not pack_id:
        return False
    from src.models.catalog import catalog

    try:
        return bool(catalog.installed(pack_id))
    except Exception:
        return False


def model_info() -> dict:
    """Current model plus every profile with availability metadata.

    Offline entries carry installed/download state; cloud entries carry
    credential source and login hints so the bottom panel can mark them.
    ..
    """
    cur = _current_model.get("name")
    from src.models.provider import ChatModel

    discovered = ChatModel.discover_status()
    avail = []
    for key, p in MODEL_PROFILES.items():
        backend = str(p.get("backend", "") or "")
        offline = backend in ("qwen", "bonsai")
        info = discovered.get(backend, {})
        avail.append({
            "name": key,
            "label": p["label"],
            "backend": backend,
            "model": str(p.get("model", "") or ""),
            "desc": p["desc"],
            "ready": bool(p.get("ready")),
            "available": bool(state.profile_available(key)),
            "offline": offline,
            "installed": _installed(key) if offline else False,
            "key_ready": bool(info.get("available")) if not offline else True,
            "source": str(info.get("source") or ""),
            "login_hint": str(info.get("login_hint") or ""),
            "oauth": bool(info.get("oauth")),
            "login_url": str(info.get("login_url") or ""),
            "current": key == cur,
        })
    return {"current": cur, "available": avail}


async def switch_model_by_name(payload: dict) -> dict:
    """Switch the active model profile by request payload name.

    ..
    """
    return await switch_model((payload or {}).get("name", ""))


def brain_info() -> dict:
    """Current brain mode plus the available modes.

    ..
    """
    mode = get_brain_mode()
    return {"mode": mode,
            "available": [{"name": "voice",
                           "desc": "full voice agent on the main LLM harness",
                           "current": mode == "voice"},
                          {"name": "harness",
                           "desc": "LLM harness only (text turns, no voice mode)",
                           "current": mode == "harness"}]}


async def switch_brain(payload: dict) -> dict:
    """Switch the brain mode by request payload name.

    ..
    """
    return await switch_brain_mode((payload or {}).get("mode", ""))


async def metrics(sid: str = "") -> dict:
    """Full runtime metrics snapshot for one optional session.

    ..
    """
    agent = await asyncio.to_thread(get_agent)
    vram, ram = await asyncio.gather(
        asyncio.to_thread(_vram),
        asyncio.to_thread(_ram_cpu),
    )
    gpu = await asyncio.to_thread(_gpu_util)
    legs = _legs_payload(agent)
    return {
        "uptime_s": time.time() - _t_boot,
        "turns": {"done": _turns["done"],
                  "total_s": round(_turns["total_s"], 1),
                  "last_s": round(_turns["last_s"], 2)},
        "queue": {"pending": _turns["active"], "locks": 0},
        "vram": vram,
        "ram": {"total_mb": ram["total_mb"], "used_mb": ram["used_mb"],
                "available_mb": ram["available_mb"]},
        "cpu": {"percent": ram["percent"], "load": ram["load"], "count": ram["count"]},
        "gpu_util": gpu,
        "health": _health_payload(),
        "context": _context_payload(agent, sid),
        "legs": legs["legs"],
        "model": legs["model"],
        "policy": legs["policy"],
    }
