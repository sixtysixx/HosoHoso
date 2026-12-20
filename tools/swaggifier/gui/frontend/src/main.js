import { Events } from "@wailsio/runtime";
import { AppService } from "../bindings/changeme/index.js";

const $ = (id) => document.getElementById(id);
const logEl = $("log");
const pill = $("statusPill");
const statusText = $("statusText");
const toastEl = $("toast");
let toastTimer;

function toast(msg) {
  clearTimeout(toastTimer);
  toastEl.textContent = msg;
  toastEl.classList.add("visible");
  toastTimer = setTimeout(() => toastEl.classList.remove("visible"), 3200);
}

function appendLog(line, cls) {
  const div = document.createElement("div");
  if (cls) div.className = cls;
  div.textContent = line;
  logEl.appendChild(div);
  logEl.scrollTop = logEl.scrollHeight;
}

let pending = [];
let rafScheduled = false;
function queueLog(line) {
  pending.push(line);
  if (!rafScheduled) {
    rafScheduled = true;
    requestAnimationFrame(() => {
      const chunk = pending.join("\n") + "\n";
      pending = [];
      rafScheduled = false;
      appendLog(chunk);
    });
  }
}

Events.On("log", (e) => queueLog(e.data));
Events.On("done", (e) => {
  setBusy(false);
  const d = e.data;
  if (d && d.success) {
    pill.className = "pill done";
    pill.textContent = "Done";
    statusText.textContent = "Operation completed successfully.";
    toast("Completed successfully.");
  } else {
    pill.className = "pill error";
    pill.textContent = "Error";
    statusText.textContent =
      d && d.error ? `Error: ${d.error}` : "Operation failed.";
    toast("Operation failed.");
  }
});

const actionButtons = [
  "btnCompress",
  "btnBuild",
  "btnConvert",
  "btnServe",
  "btnBench",
].map($);
function setBusy(busy) {
  actionButtons.forEach((b) => {
    if (b) b.disabled = busy;
  });
  const stopBtn = $("btnStop");
  if (stopBtn) stopBtn.disabled = !busy;
  pill.className = busy ? "pill running" : "pill";
  pill.textContent = busy ? "Running" : "Idle";
}

async function run(label, fn) {
  statusText.textContent = label;
  setBusy(true);
  try {
    await fn();
  } catch (err) {
    setBusy(false);
    pill.className = "pill error";
    pill.textContent = "Error";
    statusText.textContent = `Error: ${err}`;
    toast(`Error: ${err}`);
  }
}

// ---------- mode toggle (Simple / Advanced) ----------
let currentMode = "simple";
function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll("#modeSeg .seg").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  document.querySelectorAll(".advanced-only").forEach((el) => {
    el.style.display = mode === "advanced" ? "block" : "none";
  });
}
document.querySelectorAll("#modeSeg .seg").forEach((b) => {
  b.addEventListener("click", () => setMode(b.dataset.mode));
});
setMode("simple");

// ---------- GPU detection & Presets ----------
async function initGPU() {
  try {
    const gpu = await AppService.DetectGPU();
    if (gpu && gpu.name) {
      const mb = gpu.vramTotalMb || gpu.vramTotalMB || 0;
      const gb = mb > 0 ? `${Math.round(mb / 1024)}GB` : "";
      const vramStr = gb ? ` (${gb} VRAM)` : "";
      $("gpuInfoHint").textContent =
        `Detected: ${gpu.name}${vramStr} — Recommended: ${gpu.recommended}`;
    } else {
      $("gpuInfoHint").textContent = "Standard Device Detected";
    }
  } catch (err) {
    $("gpuInfoHint").textContent = "Device detection ready";
  }
}
initGPU();

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const p = btn.dataset.preset;
    if (p === "speed") {
      $("f-bpw").value = "2.6";
      $("c-speed").checked = true;
      $("c-quality4Bit").checked = false;
      $("c-ple").checked = true;
      toast("Applied Speed / Ada Preset (2.6 bpw)");
    } else if (p === "balanced") {
      $("f-bpw").value = "4.0";
      $("c-speed").checked = false;
      $("c-quality4Bit").checked = true;
      $("c-ple").checked = true;
      toast("Applied Balanced 4-bit Preset");
    } else if (p === "extreme") {
      $("f-bpw").value = "1.5";
      $("c-speed").checked = true;
      $("c-quality4Bit").checked = false;
      $("c-ple").checked = true;
      toast("Applied High Compression Preset");
    }
  });
});

// ---------- backend toggle ----------
let backend = "llama";
const archNotes = {
  blackwell:
    "Blackwell (sm_120) target: native MX8 expert packing without DQ8.",
  ada: "Ada (sm_89) target: DQ8 pack option stores layers 20 to 23 as Q8_0 instead of MXFP8.",
  "ada-peer":
    "Ada + 30-series peer target: expert split and pcie balancing enabled.",
};
function setBackend(name) {
  backend = name;
  document.querySelectorAll("#backendSeg .seg").forEach((b) => {
    b.classList.toggle("active", b.dataset.backend === name);
  });
  const isLlama = name === "llama";
  $("llamaPanel").classList.toggle("hidden", !isLlama);
  $("swaggifierPanel").classList.toggle("hidden", isLlama);
  const note = $("archNote");
  if (note) note.textContent = archNotes[name] || "";
  statusText.textContent = isLlama
    ? "Ready to compress GGUF via llama.cpp backend."
    : `Swaggifier backend set to ${name}.`;
}
document
  .querySelectorAll("#backendSeg .seg")
  .forEach((b) =>
    b.addEventListener("click", () => setBackend(b.dataset.backend)),
  );

// ---------- file pickers ----------
const pickers = {
  model: () => AppService.PickFile("gguf"),
  out: () => AppService.PickSave("gguf"),
  llamaDir: () => AppService.PickDir(),
  imatrix: () => AppService.PickFile("gguf"),
  calibration: () => AppService.PickFile("text"),
  routingStats: () => AppService.PickFile("any"),
  gptqStats: () => AppService.PickFile("any"),
  ablDirection: () => AppService.PickFile("any"),
  swaggifierDir: () => AppService.PickDir(),
  checkpoint: () => AppService.PickDir(),
  pack: () => AppService.PickSave("swaggifier"),
};
const pickTargets = {
  model: "f-model",
  out: "f-out",
  llamaDir: "f-llamaDir",
  imatrix: "f-imatrix",
  calibration: "f-calibration",
  routingStats: "f-routingStats",
  gptqStats: "f-gptqStats",
  ablDirection: "f-ablDirection",
  swaggifierDir: "b-swaggifierDir",
  checkpoint: "b-checkpoint",
  pack: "b-pack",
};
document.querySelectorAll("[data-pick]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const key = btn.dataset.pick;
    const picker = pickers[key];
    const targetId = pickTargets[key];
    if (picker && targetId) {
      try {
        const path = await picker();
        if (path) $(targetId).value = path;
      } catch (err) {
        console.error(err);
      }
    }
  });
});

// ---------- llama.cpp compress ----------
$("btnCompress").addEventListener("click", () => {
  const modelInput = $("f-model").value.trim();
  if (!modelInput) {
    toast("Please provide a source model path or Hugging Face URL");
    return;
  }
  const req = {
    model: modelInput,
    out: $("f-out").value.trim(),
    targetBpw: parseFloat($("f-bpw").value) || 2.6,
    llamaDir: $("f-llamaDir").value.trim(),
    speed: $("c-speed").checked,
    quality4Bit: $("c-quality4Bit").checked,
    asymmetric: $("c-asymmetric").checked,
    safeguards: $("c-safeguards").checked,
    ple: $("c-ple").checked,
    routingStats: $("f-routingStats").value.trim(),
    awq: $("c-awq").checked,
    gptqStats: $("f-gptqStats").value.trim(),
    flashAttention: $("c-flashAttention").checked,
    kvCache: $("c-kvCache").checked,
    imatrix: $("f-imatrix").value.trim(),
    calibration: $("f-calibration").value.trim(),
    ablDirection: $("f-ablDirection").value.trim(),
    ablLayer: parseInt($("f-ablLayer").value, 10) || 16,
    ablStrength: parseFloat($("f-ablStrength").value) || 1.5,
  };
  run("Compressing model with Swaggifier...", () => AppService.Compress(req));
});

// ---------- updater ----------
let pendingUpdate = null;
const updateBanner = $("updateBanner");

async function initVersion() {
  try {
    const v = await AppService.GetVersion();
    if (v) $("versionLabel").textContent = `v${v}`;
  } catch (e) {}
}

$("btnCheckUpdate").addEventListener("click", async () => {
  try {
    const info = await AppService.CheckUpdate();
    if (info && info.available) {
      pendingUpdate = info.downloadURL;
      $("updateTitle").textContent = `Update available: v${info.version}`;
      $("updateNotes").textContent = info.notes || "";
      updateBanner.classList.remove("hidden");
      toast("New update available!");
    } else {
      toast("You are on the latest version.");
    }
  } catch (e) {
    toast(`Update check failed: ${e}`);
  }
});

$("btnApplyUpdate").addEventListener("click", async () => {
  if (!pendingUpdate) return;
  updateBanner.classList.add("hidden");
  run("Downloading and installing update...", async () => {
    const msg = await AppService.ApplyUpdate(pendingUpdate);
    toast(msg);
  });
});

$("btnDismissUpdate").addEventListener("click", () => {
  updateBanner.classList.add("hidden");
});

initVersion();

// ---------- swaggifier actions ----------
function swaggifierReq() {
  return {
    backend: backend,
    swaggifierDir: $("b-swaggifierDir").value.trim(),
    checkpoint: $("b-checkpoint").value.trim(),
    swaggifierModels: $("b-models").value.trim(),
    packOut: $("b-pack").value.trim(),
    dq8: $("c-dq8").checked,
  };
}
$("btnBuild").addEventListener("click", () =>
  run("Building swaggifier (can take tens of minutes)…", () =>
    AppService.SwaggifierBuild(swaggifierReq()),
  ),
);
$("btnConvert").addEventListener("click", () =>
  run("Converting checkpoint to .swaggifier pack…", () =>
    AppService.SwaggifierConvert(swaggifierReq()),
  ),
);
$("btnServe").addEventListener("click", () =>
  run("Serving pack…", () => AppService.SwaggifierServe(swaggifierReq())),
);
$("btnBench").addEventListener("click", () =>
  run("Benching pack…", () => AppService.SwaggifierBench(swaggifierReq())),
);

// ---------- stop / clear ----------
$("btnStop").addEventListener("click", async () => {
  try {
    await AppService.Stop();
    toast("Stop requested.");
  } catch (e) {}
});
$("btnClear").addEventListener("click", () => {
  logEl.innerHTML = "";
});

appendLog(
  "Swaggifier ready. Pick Simple/Advanced mode or backend above.",
  "ok",
);
