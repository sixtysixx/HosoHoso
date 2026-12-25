import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  CircleDot,
  ExternalLink,
  Gauge,
  Heart,
  KeyRound,
  RefreshCw,
  Server,
  Terminal,
} from "lucide-react";

import { TrendChart } from "./charts";
import { RequestMonitor } from "./MonitorView";
import { Badge } from "./components/ui/badge";
import { Button } from "./components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "./components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "./components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "./components/ui/dropdown-menu";
import { Input } from "./components/ui/input";
import { Progress } from "./components/ui/progress";
import { ScrollArea } from "./components/ui/scroll-area";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "./components/ui/table";
import {
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "./components/ui/tabs";
import { cn } from "./lib/utils";

const HIST = 240;
const MAXLOG = 500;
const MIN_READ = 512;

type LogLine = {
  t?: number;
  src?: string;
  lvl?: string;
  msg?: string;
  id?: number;
};

const num = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);
const clamp = (v: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, v));

function fmt(n: unknown, d = 0) {
  if (!num(n)) return "-";
  return n.toLocaleString("en-US", {
    minimumFractionDigits: d,
    maximumFractionDigits: d,
  });
}
function kt(n: unknown) {
  if (!num(n)) return "-";
  if (Math.abs(n) >= 1e6) return `${+(n / 1e6).toFixed(1)}M`;
  if (Math.abs(n) >= 1e3) return `${+(n / 1e3).toFixed(1)}k`;
  return fmt(n);
}
const big = (n: unknown) =>
  !num(n) ? "-" : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : kt(n);
const gib = (b: unknown) => (num(b) ? (b / 2 ** 30).toFixed(1) : "-");
const clock = (t: number) =>
  new Date(t).toLocaleTimeString([], { hour12: false });
function dur(ms: unknown) {
  if (!num(ms) || ms <= 0) return "-";
  if (ms < 60000) return `${Math.round(ms / 1000)} s`;
  if (ms < 3600000) return `${Math.round(ms / 60000)} min`;
  return `${(ms / 3600000).toFixed(1)} h`;
}
function usd(v: unknown) {
  if (!num(v) || v === 0) return "$0";
  if (v < 0.01) return `$${v.toFixed(4)}`;
  if (v < 1) return `$${v.toFixed(3)}`;
  if (v < 100) return `$${v.toFixed(2)}`;
  return `$${fmt(v, 2)}`;
}
const tail = (a: unknown, n = HIST): (number | null)[] =>
  (Array.isArray(a) ? a.slice(-n) : []).map((x) => (num(x) ? x : null));
const readOf = (x: any) => (x?.prompt_tokens || 0) - (x?.reused || 0);
const realRead = (x: any) => (x?.prompt_ms || 0) > 0 && readOf(x) >= MIN_READ;
const readRate = (x: any) => readOf(x) / (x.prompt_ms / 1000);
function bestRead(best: any, reqs: any[]) {
  if (best?.prefill) return best.prefill;
  const top = reqs
    .filter(realRead)
    .sort((a, b) => readRate(b) - readRate(a))[0];
  return top
    ? {
        tok_s: readRate(top),
        id: top.id,
        read_tokens: readOf(top),
        time: top.time,
        recent: true,
      }
    : null;
}

const HEAT = [
  [0, [42, 51, 60]],
  [0.3, [61, 42, 92]],
  [0.48, [124, 58, 237]],
  [0.64, [167, 139, 250]],
  [0.82, [201, 184, 255]],
  [1, [241, 237, 255]],
] as const;
function heatAt(t: number) {
  t = clamp(t, 0, 1);
  let i = HEAT.findIndex((s) => s[0] >= t);
  if (i < 0) i = HEAT.length - 1;
  const b = HEAT[Math.max(1, i)];
  const a = HEAT[Math.max(0, i - 1)];
  const f = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]);
  return `rgb(${a[1].map((c, k) => Math.round(c + (b[1][k] - c) * f)).join(",")})`;
}
const heatTop = (best: unknown, v: unknown) =>
  Math.max(400, Math.ceil((Math.max(num(best) ? best : 0, num(v) ? v : 0) * 1.1) / 100) * 100);

function stateWord(live: any, name: string): [string, string] {
  const p = live?.phase;
  if (live?.state !== "generating" || live?.slots?.active !== 1 || !p)
    return [name, ""];
  if (p === "thinking") return ["Thinking", ""];
  if (p === "answering") return ["Answering", ""];
  if (p.startsWith("writing a tool call") || p === "tool call complete")
    return ["Tool call", p.replace(/^writing a tool call: /, "Tool call: ")];
  return [name, ""];
}
const stateLabel: Record<string, string> = {
  idle: "Idle",
  generating: "Generating",
  reading: "Reading",
  loading: "Loading",
  unloaded: "Unloaded",
  asleep: "Asleep",
};

function parseFrames(accept: (data: any) => void) {
  let pending = "";
  return (chunk: string) => {
    pending += chunk;
    if (pending.length > 8 * 1024 * 1024) throw new Error("Oversized log frame");
    let boundary: number;
    while ((boundary = pending.indexOf("\n\n")) >= 0) {
      const frame = pending.slice(0, boundary);
      pending = pending.slice(boundary + 2);
      const data = frame
        .split("\n")
        .filter((x) => x.startsWith("data: "))
        .map((x) => x.slice(6))
        .join("\n");
      if (data) accept(JSON.parse(data));
    }
  };
}

function useStream(
  path: () => string,
  onData: (data: any) => void,
  onStatus: (status: string) => void,
  apiKey: string,
  nonce: number,
) {
  const onDataRef = useRef(onData);
  const onStatusRef = useRef(onStatus);
  onDataRef.current = onData;
  onStatusRef.current = onStatus;
  useEffect(() => {
    let stopped = false;
    let controller: AbortController | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    async function connect() {
      if (retry) clearTimeout(retry);
      retry = null;
      controller?.abort();
      if (stopped) return;
      const own = (controller = new AbortController());
      let reader: ReadableStreamDefaultReader<Uint8Array> | null = null;
      try {
        onStatusRef.current("connecting");
        const r = await fetch(path(), {
          signal: own.signal,
          cache: "no-store",
          headers: apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
        });
        if (own.signal.aborted) return;
        if (r.status === 401) {
          onStatusRef.current("locked");
          return;
        }
        if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
        reader = r.body.getReader();
        const decoder = new TextDecoder();
        const parse = parseFrames((data) => {
          onDataRef.current(data);
          onStatusRef.current("live");
        });
        while (!own.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) throw new Error("Connection closed");
          if (!own.signal.aborted) parse(decoder.decode(value, { stream: true }));
        }
      } catch {
        if (own.signal.aborted || stopped) return;
        onStatusRef.current("offline");
        retry = setTimeout(connect, 2000);
      } finally {
        if (reader) {
          try {
            await reader.cancel();
          } catch {
            /* already closed */
          }
          reader.releaseLock();
        }
      }
    }
    connect();
    return () => {
      stopped = true;
      if (retry) clearTimeout(retry);
      controller?.abort();
    };
  }, [path, apiKey, nonce]);
}

const TIER_COLORS = {
  vram: "var(--t-vram)",
  peer: "var(--t-peer)",
  cpu: "var(--t-cpu)",
  ssd: "var(--warn)",
};

function TierBar({ tiers, cells = 160 }: { tiers: any[]; cells?: number }) {
  const known = tiers.filter((t) => num(t[2]));
  const total = known.reduce((n, t) => n + Math.max(0, t[2]), 0);
  const counts = tiers.map(() => 0);
  if (total > 0) {
    let left = cells;
    const sorted = tiers
      .map((t, i) => [num(t[2]) ? Math.max(0, t[2]) : 0, i] as const)
      .sort((a, b) => b[0] - a[0]);
    for (const [share, i] of sorted) {
      const n = Math.min(left, Math.round((share / total) * cells));
      counts[i] += n;
      left -= n;
    }
    if (left > 0) counts[sorted[0][1]] += left;
  }
  return (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(10px,1fr))] gap-1">
      {tiers.flatMap((t, i) =>
        Array.from({ length: counts[i] }).map((_, k) => (
          <span
            key={`${i}-${k}`}
            className="aspect-square rounded-[2px] opacity-80"
            style={{ background: t[1] }}
          />
        )),
      )}
    </div>
  );
}

function Hero({
  M,
  smooth,
}: {
  M: any;
  smooth: boolean;
}) {
  const live = M.live || {};
  const hist = M.history || {};
  const reqs: any[] = M.requests || [];
  const slots: any[] = M.slots || [];
  const best = M.best || {};
  const total = slots.length || live.slots?.total || 0;
  const generating = live.state === "generating";
  const reading = live.state === "reading";
  const liveDec = generating && num(live.tok_s);
  const dec = liveDec ? live.tok_s : 0;
  const decColor = liveDec
    ? heatAt(
        Math.max(0.56, clamp(dec / heatTop(best.decode?.tok_s, dec), 0, 1)),
      )
    : undefined;
  const r = reqs[0];
  const rp = reqs.find(realRead);
  const livePre =
    reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : 0;
  const bp = bestRead(best, reqs);
  const preColor = livePre
    ? heatAt(
        Math.max(0.56, clamp(pre / heatTop(bp?.tok_s, pre), 0, 1)),
      )
    : undefined;
  const act = slots.filter((s) => s.is_processing).length;
  const promptHit =
    r && r.prompt_tokens > 0 && num(r.reused)
      ? Math.round((r.reused / r.prompt_tokens) * 100)
      : null;
  const conv = M.conversation || {};
  const cached =
    !["unloaded", "asleep", "loading"].includes(live.state) &&
    num(conv.parked) &&
    conv.parked > 0;

  const eng = M.engine || {};
  const resident =
    !eng.spill &&
    num(eng.expert_slots) &&
    num(eng.expert_total) &&
    eng.expert_total > 0 &&
    eng.expert_slots >= eng.expert_total;
  const peer = r && num(r.pcie_share) ? r.pcie_share : null;
  const hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill;
  const ssd = spill
    ? r && num(r.ssd_share)
      ? r.ssd_share
      : hit == null
        ? null
        : 0
    : 0;
  const peers = Math.max(0, ((M.hardware || {}).gpus || []).length - 1);
  const tiers: any[] = [
    ["VRAM", TIER_COLORS.vram, hit == null ? null : hit * (1 - (peer || 0))],
  ];
  if (peer != null)
    tiers.push([
      peers > 1 ? `Peer cards x${peers}` : peers === 1 ? "Peer card" : "Over PCIe",
      TIER_COLORS.peer,
      peer,
    ]);
  tiers.push([
    "CPU - RAM",
    TIER_COLORS.cpu,
    hit == null
      ? null
      : Math.max(0, (1 - hit) * (1 - (peer || 0)) - (ssd || 0)),
  ]);
  if (spill) tiers.push(["SSD", TIER_COLORS.ssd, ssd]);
  const held =
    num(eng.expert_slots) && num(eng.expert_total)
      ? `${fmt(eng.expert_slots)} of ${fmt(eng.expert_total)} experts held in VRAM slots`
      : "";

  return (
    <section
      aria-label="Speed and where the experts live"
      className="grid gap-px border-b border-[var(--line)] bg-[var(--line-soft)] lg:grid-cols-[1.15fr_1fr_0.9fr]"
    >
      <div className="flex min-h-[220px] flex-col justify-between gap-3 bg-[var(--hosohoso-950)] px-5 pt-5">
        <div>
          <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-[0.12em] text-[var(--fg-2)]">
            Decode
            <span className="font-normal normal-case tracking-normal text-[var(--fg-3)]">
              current tps
            </span>
            {total > 1 && liveDec ? (
              <span className="ml-auto font-mono text-[11px] normal-case tracking-normal text-[var(--fg-3)]">
                all slots
              </span>
            ) : null}
          </div>
          <div
            className="tabular mt-2 text-5xl font-medium leading-none tracking-tight"
            style={{ color: decColor }}
            title={
              liveDec
                ? `Current ${fmt(dec, 1)} tok/s`
                : "Current 0.0 tok/s (idle)"
            }
          >
            {liveDec ? dec.toFixed(1) : "0.0"}
            <span className="ml-2 text-base font-normal text-[var(--fg-3)]">
              tok/s
            </span>
          </div>
          <div className="mt-2 text-xs text-[var(--fg-3)]">
            {total > 1
              ? `${total} slots - ${act ? `${act} busy` : "idle"}`
              : act
                ? "1 slot - busy"
                : "1 slot - idle"}
            {cached
              ? ` - ${conv.parked} chat${conv.parked === 1 ? "" : "s"} cached - ${gib(conv.bytes)} GiB`
              : ""}
          </div>
        </div>
        <div className="-mx-1">
          <TrendChart
            values={tail(hist.tok_s)}
            color={liveDec ? "#a78bfa" : "#9aa4ad"}
            height={120}
            smooth={smooth}
          />
        </div>
      </div>

      <div className="flex min-h-[220px] flex-col justify-between gap-3 bg-[var(--hosohoso-950)] px-5 pt-5">
        <div>
          <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-[0.12em] text-[var(--fg-2)]">
            Prefill
            <span className="font-normal normal-case tracking-normal text-[var(--fg-3)]">
              current tps
            </span>
          </div>
          <div
            className="tabular mt-2 text-3xl font-medium leading-none tracking-tight"
            style={{ color: preColor }}
          >
            {num(pre) ? fmt(pre) : "0"}
            <span className="ml-2 text-sm font-normal text-[var(--fg-3)]">
              tok/s
            </span>
          </div>
          <div className="mt-2 h-4 truncate text-xs text-[var(--fg-3)]">
            {r && num(r.prompt_tokens)
              ? `last prompt ${fmt(r.prompt_tokens)} tok${num(r.prompt_ms) ? ` in ${(r.prompt_ms / 1000).toFixed(2)} s` : ""}${promptHit != null ? ` - ${promptHit}% cached` : ""}`
              : ""}
          </div>
        </div>
        <div className="-mx-1">
          <TrendChart
            values={tail(hist.prefill_tok_s_mean)}
            color={livePre ? "#a78bfa" : "#9aa4ad"}
            height={120}
            smooth={smooth}
          />
        </div>
      </div>

      <div className="flex min-h-[220px] flex-col gap-3 bg-[var(--hosohoso-950)] px-5 py-5">
        <div
          className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--fg-2)]"
          title={[spill ? "SSD in use" : resident ? "All in VRAM" : "Where the last request's expert lookups were served", held]
            .filter(Boolean)
            .join("\n")}
        >
          Experts
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px]">
          {tiers.map((t) => (
            <span key={t[0]} className="inline-flex items-center gap-1.5">
              <i
                className="inline-block h-2 w-2 rounded-[2px]"
                style={{ background: t[1] }}
              />
              <span className="text-[var(--fg-3)]">{t[0]}</span>
              <b className="font-medium text-[var(--fg-2)]">
                {num(t[2]) ? `${(t[2] * 100).toFixed(1)}%` : "-"}
              </b>
            </span>
          ))}
        </div>
        <div className="flex-1">
          <TierBar tiers={tiers} />
        </div>
        <div className="font-mono text-[11px] text-[var(--fg-3)]">
          {held || (resident ? "All routed experts are resident in VRAM" : "")}
        </div>
      </div>
    </section>
  );
}

function Stat({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <Card className="bg-[rgba(21,26,31,.45)] shadow-none">
      <CardContent className="p-3">
        <div className="text-[11px] uppercase tracking-[0.1em] text-[var(--fg-3)]">
          {label}
        </div>
        <div className="tabular mt-1 text-xl font-medium">{value}</div>
        {sub ? (
          <div className="mt-0.5 truncate text-[11px] text-[var(--fg-3)]">
            {sub}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}

function RequestsPane({ M, onTab }: { M: any; onTab: (t: string) => void }) {
  const reqs: any[] = M.requests || [];
  const queue: any[] = M.live?.queue || [];
  const best = M.best || {};
  const bp = bestRead(best, reqs);
  const totals = M.totals || {};
  const top = reqs.slice(0, 8);
  const maxTok = Math.max(
    1,
    ...reqs.slice(0, 12).map((r) => (r.prompt_tokens || 0) + (r.output_tokens || 0)),
  );
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat
          label="Best decode"
          value={best.decode ? `${fmt(best.decode.tok_s, 1)}` : "-"}
          sub={
            best.decode
              ? `${best.decode.id || ""} - ${fmt(best.decode.output_tokens)} tokens`
              : "waiting for a request"
          }
        />
        <Stat
          label="Best prefill"
          value={bp ? fmt(bp.tok_s) : "-"}
          sub={
            bp
              ? `${bp.id || ""} - ${fmt(bp.read_tokens)} tokens read`
              : "needs at least 512 new tokens"
          }
        />
        <Stat
          label="Session"
          value={`${fmt(totals.requests)} req`}
          sub={`${big(totals.prompt)} prompt - ${big(totals.written)} output`}
        />
        <Stat
          label="Est. cost"
          value={usd(totals.cost_usd)}
          sub={`since ${totals.since ? new Date(totals.since * 1000).toLocaleDateString() : "-"}`}
        />
      </div>

      {queue.length ? (
        <Card className="shadow-none">
          <CardHeader className="py-3">
            <CardTitle>Queue - {queue.length}</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-wrap gap-2 pt-0 font-mono text-xs">
            {queue.map((q, i) => (
              <Badge key={i} variant="warn">
                {q.id || `#${i + 1}`}
                {q.slot != null ? ` - slot ${q.slot}` : ""}
              </Badge>
            ))}
          </CardContent>
        </Card>
      ) : null}

      <div className="grid gap-4 xl:grid-cols-[1.5fr_1fr]">
        <Card className="min-w-0 shadow-none">
          <CardHeader className="flex-row items-center justify-between py-3">
            <CardTitle>Recent requests</CardTitle>
            <span className="font-mono text-[11px] text-[var(--fg-3)]">
              newest first - {reqs.length} shown
            </span>
          </CardHeader>
          <CardContent className="p-0">
            {reqs.length ? (
              <Table>
                <TableHeader>
                  <TableRow className="hover:bg-transparent">
                    <TableHead>#</TableHead>
                    <TableHead>Slot</TableHead>
                    <TableHead className="text-right">Prompt</TableHead>
                    <TableHead className="text-right">Cached</TableHead>
                    <TableHead className="text-right">Output</TableHead>
                    <TableHead className="text-right">tok/s</TableHead>
                    <TableHead className="text-right">TTFT</TableHead>
                    <TableHead className="text-right">Time</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {top.map((r, i) => (
                    <TableRow key={r.id || i}>
                      <TableCell className="text-[var(--fg)]">{r.id || "-"}</TableCell>
                      <TableCell className="text-[var(--fg-3)]">
                        {r.slot == null ? "any" : r.slot}
                      </TableCell>
                      <TableCell className="text-right">
                        {fmt(r.prompt_tokens)}
                      </TableCell>
                      <TableCell className="text-right text-[var(--fg-3)]">
                        {r.prompt_tokens > 0 && num(r.reused)
                          ? `${Math.round((r.reused / r.prompt_tokens) * 100)}%`
                          : "-"}
                      </TableCell>
                      <TableCell className="text-right">
                        {fmt(r.output_tokens)}
                      </TableCell>
                      <TableCell className="text-right text-[var(--fg)]">
                        {num(r.decode_tok_s) ? fmt(r.decode_tok_s, 1) : "-"}
                      </TableCell>
                      <TableCell className="text-right text-[var(--fg-3)]">
                        {num(r.ttft_s) ? `${fmt(r.ttft_s, 2)} s` : "-"}
                      </TableCell>
                      <TableCell className="text-right text-[var(--fg-3)]">
                        {num(r.time) ? clock(r.time * 1000) : "-"}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            ) : (
              <div className="px-4 py-10 text-center text-sm text-[var(--fg-3)]">
                No requests yet.
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="min-w-0 shadow-none">
          <CardHeader className="py-3">
            <CardTitle>Tokens per request</CardTitle>
          </CardHeader>
          <CardContent className="space-y-2.5 pt-0">
            {reqs.slice(0, 12).length ? (
              reqs.slice(0, 12).map((r, i) => {
                const prompt = r.prompt_tokens || 0;
                const reused = r.reused || 0;
                const out = r.output_tokens || 0;
                return (
                  <button
                    key={r.id || i}
                    onClick={() => onTab("requests")}
                    className="grid w-full grid-cols-[5.5rem_1fr_6rem] items-center gap-2 text-left font-mono text-[11px]"
                  >
                    <span className="truncate text-[var(--fg-2)]">
                      {r.id || `req ${i + 1}`}
                    </span>
                    <span className="flex h-2.5 overflow-hidden rounded-sm bg-[var(--hosohoso-800)]">
                      <span
                        style={{
                          width: `${((prompt - reused) / maxTok) * 100}%`,
                          background: "var(--t-peer)",
                        }}
                      />
                      <span
                        style={{
                          width: `${(reused / maxTok) * 100}%`,
                          background: "var(--hosohoso-500)",
                        }}
                      />
                      <span
                        style={{
                          width: `${(out / maxTok) * 100}%`,
                          background: "var(--accent)",
                        }}
                      />
                    </span>
                    <span className="whitespace-nowrap text-right text-[var(--fg-3)]">
                      {kt(prompt)} / {kt(out)}
                    </span>
                  </button>
                );
              })
            ) : (
              <div className="py-8 text-center text-sm text-[var(--fg-3)]">
                Request history will appear here.
              </div>
            )}
            <div className="flex flex-wrap gap-3 pt-2 font-mono text-[10px] text-[var(--fg-3)]">
              <span>
                <i className="mr-1 inline-block h-2 w-2" style={{ background: "var(--t-peer)" }} />
                read
              </span>
              <span>
                <i className="mr-1 inline-block h-2 w-2" style={{ background: "var(--hosohoso-500)" }} />
                cached
              </span>
              <span>
                <i className="mr-1 inline-block h-2 w-2" style={{ background: "var(--accent)" }} />
                output
              </span>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function SlotsPane({ M, smooth }: { M: any; smooth: boolean }) {
  const slots: any[] = M.slots || [];
  const reqs: any[] = M.requests || [];
  const hist = M.history || {};
  const total = slots.length || M.live?.slots?.total || 0;
  const recent = (s: any) => reqs.find((r) => r.slot === s.id) || {};
  const shown = slots.filter(
    (s) => total <= 4 || s.is_processing || (s.tok_s || 0) > 0,
  );
  if (!total) return <Empty text="No slots reported." />;
  if (!shown.length)
    return (
      <Empty text={`No slots in use. ${total} slots available. Busy and recent ones are listed here.`} />
    );
  const seriesFor = (s: any): number[] => {
    // the telemetry's per-slot series: one list per slot, in slot-table row order, and a row's id is its index
    const arr = (hist.slot_tok_s || [])[s.id];
    if (Array.isArray(arr)) return tail(arr);
    return [s.is_processing ? s.tok_s || 0 : recent(s).decode_tok_s || 0];
  };
  return (
    <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
      {shown.map((s) => {
        const r = recent(s);
        const used = s.ctx_used || 0;
        const ctx = s.n_ctx || M.engine?.max_context || 0;
        const pct = ctx ? clamp((used / ctx) * 100, 0, 100) : 0;
        return (
          <Card key={s.id} className="min-w-0 shadow-none">
            <CardContent className="p-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm text-[var(--fg)]">
                    Slot {s.id}
                  </span>
                  <Badge variant={s.is_processing ? "default" : "outline"}>
                    {s.is_processing ? s.state || "busy" : "idle"}
                  </Badge>
                </div>
                <span className="tabular text-sm">
                  {s.is_processing ? fmt(s.tok_s, 1) : num(r.decode_tok_s) ? fmt(r.decode_tok_s, 1) : "-"}
                  <span className="ml-1 text-[10px] text-[var(--fg-3)]">tok/s</span>
                </span>
              </div>
              <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-[var(--fg-3)]">
                <span>{s.api || s.kind || "request"}</span>
                <span>
                  {kt(used)} / {ctx ? kt(ctx) : "-"} ctx
                </span>
              </div>
              <Progress value={pct} className="mt-1.5" />
              <div className="mt-2 -mx-1 h-12">
                <TrendChart
                  values={seriesFor(s)}
                  color={s.is_processing ? "#a78bfa" : "#56616c"}
                  height={48}
                  smooth={smooth}
                />
              </div>
              <div className="mt-2 grid grid-cols-3 gap-2 border-t border-[var(--line-soft)] pt-2 font-mono text-[11px]">
                <div>
                  <div className="text-[var(--fg-3)]">prompt</div>
                  <div>{fmt(s.prompt_tokens ?? r.prompt_tokens)}</div>
                </div>
                <div>
                  <div className="text-[var(--fg-3)]">reused</div>
                  <div>{fmt(s.reused ?? r.reused)}</div>
                </div>
                <div>
                  <div className="text-[var(--fg-3)]">generated</div>
                  <div>{fmt(s.generated ?? r.output_tokens)}</div>
                </div>
                <div>
                  <div className="text-[var(--fg-3)]">TTFT</div>
                  <div>
                    {num(s.ttft_s) ? `${fmt(s.ttft_s, 2)} s` : num(r.ttft_s) ? `${fmt(r.ttft_s, 2)} s` : "-"}
                  </div>
                </div>
                <div>
                  <div className="text-[var(--fg-3)]">draft</div>
                  <div>{num(s.draft_len) ? fmt(s.draft_len, 1) : num(r.draft_len) ? fmt(r.draft_len, 1) : "-"}</div>
                </div>
                <div>
                  <div className="text-[var(--fg-3)]">accepted</div>
                  <div>
                    {num(s.drafts_accepted) && num(s.drafts_offered)
                      ? `${s.drafts_accepted}/${s.drafts_offered}`
                      : "-"}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        );
      })}
    </div>
  );
}

function HwPane({ M, smooth }: { M: any; smooth: boolean }) {
  const hw = M.hardware || {};
  const st = M.hardware_static || {};
  const hist = M.history || {};
  const gpus: any[] = hw.gpus || [];
  const histGpus: any[] = hist.gpus || [];
  const histFor = (g: any) =>
    histGpus.find((x) => x?.index === g.index) || {};
  const eng = M.engine || {};
  const T = hw.ram_total || 1;
  const parts = hw.ram_parts;
  const ramSegs: any[] = parts
    ? [
        ["Experts", TIER_COLORS.cpu, parts.experts],
        ["Other", "#4a5560", parts.other],
        ["Available", "#1d242b", Math.max(0, T - (hw.ram_used || 0))],
      ]
    : [["Used", "#56616c", hw.ram_used || 0]];
  const ccd: any[] = hw.cpu_ccd || [];
  return (
    <div className="space-y-4">
      {gpus.length ? (
        <div
          className={cn(
            "grid gap-3",
            gpus.length === 1 ? "grid-cols-1" : "md:grid-cols-2",
          )}
        >
          {gpus.map((g) => {
            const h = histFor(g);
            const memPct = num(g.mem_used_pct)
              ? g.mem_used_pct
              : g.mem_used && g.mem_total
                ? (g.mem_used / g.mem_total) * 100
                : null;
            const load = num(g.load) ? g.load : num(g.util) ? g.util : null;
            const vp = g.vram_parts;
            return (
              <Card key={g.index} className="min-w-0 shadow-none">
                <CardContent className="p-4">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <Gauge className="h-4 w-4 shrink-0 text-[var(--accent)]" />
                      <span className="truncate text-sm font-medium">
                        GPU {g.index}
                        {g.name ? ` - ${g.name}` : ""}
                      </span>
                    </div>
                    <span className="tabular text-sm">
                      {num(load) ? `${Math.round(load)}%` : "-"}
                    </span>
                  </div>
                  <div className="mt-3 grid gap-4 sm:grid-cols-2">
                    <div>
                      <div className="mb-1 flex justify-between font-mono text-[11px] text-[var(--fg-3)]">
                        <span>load</span>
                        <span>{num(load) ? `${Math.round(load)}%` : "-"}</span>
                      </div>
                      <TrendChart
                        values={tail(h.load ?? h.util, 48)}
                        color="#a78bfa"
                        height={54}
                        smooth={smooth}
                      />
                    </div>
                    <div>
                      <div className="mb-1 flex justify-between font-mono text-[11px] text-[var(--fg-3)]">
                        <span>VRAM</span>
                        <span>
                          {gib(g.mem_used)} / {gib(g.mem_total)} GiB
                        </span>
                      </div>
                      <Progress value={memPct || 0} />
                      {vp ? (
                        <div className="mt-2 flex h-2 overflow-hidden rounded-sm bg-[var(--hosohoso-800)]">
                          <span
                            style={{
                              width: `${(vp.experts / Math.max(1, g.mem_used)) * 100}%`,
                              background: "var(--t-vram)",
                            }}
                          />
                          <span
                            style={{
                              width: `${(vp.kv / Math.max(1, g.mem_used)) * 100}%`,
                              background: "var(--accent)",
                            }}
                          />
                          <span
                            style={{
                              width: `${(vp.other / Math.max(1, g.mem_used)) * 100}%`,
                              background: "var(--hosohoso-500)",
                            }}
                          />
                        </div>
                      ) : null}
                    </div>
                  </div>
                  <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 border-t border-[var(--line-soft)] pt-2 font-mono text-[11px] text-[var(--fg-3)]">
                    {num(g.power) ? (
                      <span>
                        power{" "}
                        <b className="font-medium text-[var(--fg-2)]">
                          {fmt(g.power)} W
                        </b>
                      </span>
                    ) : null}
                    {num(g.temp) ? (
                      <span>
                        temp{" "}
                        <b className="font-medium text-[var(--fg-2)]">
                          {fmt(g.temp)} C
                        </b>
                      </span>
                    ) : null}
                    {num(g.expert_slots) ? (
                      <span>
                        experts{" "}
                        <b className="font-medium text-[var(--fg-2)]">
                          {fmt(g.expert_slots)}
                        </b>
                      </span>
                    ) : null}
                    {num(g.pcie_gen) && g.pcie_width ? (
                      <span>
                        PCIe{" "}
                        <b className="font-medium text-[var(--fg-2)]">
                          gen{g.pcie_gen} x{g.pcie_width}
                        </b>
                      </span>
                    ) : null}
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      ) : (
        <Empty text="No GPU readings." />
      )}

      <div className="grid gap-3 md:grid-cols-2">
        <Card className="shadow-none">
          <CardHeader className="py-3">
            <CardTitle>
              {st.cpu_name || "CPU"}
              {num(hw.cpu) ? (
                <span className="ml-2 font-mono text-[11px] normal-case tracking-normal">
                  {Math.round(hw.cpu)}%
                </span>
              ) : null}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 pt-0">
            {ccd.length ? (
              ccd.map((v, i) => (
                <div
                  key={i}
                  className="grid grid-cols-[3.5rem_1fr_2.5rem] items-center gap-2 font-mono text-[11px] text-[var(--fg-3)]"
                >
                  <span>CCD {i}</span>
                  <Progress value={num(v) ? v : 0} />
                  <span className="text-right">{num(v) ? `${Math.round(v)}%` : "-"}</span>
                </div>
              ))
            ) : (
              <div className="font-mono text-[11px] text-[var(--fg-3)]">
                {num(hw.cpu) ? `${Math.round(hw.cpu)}% load` : "No CPU load reading."}
              </div>
            )}
          </CardContent>
        </Card>
        <Card className="shadow-none">
          <CardHeader className="flex-row items-baseline justify-between py-3">
            <CardTitle>RAM</CardTitle>
            <span className="font-mono text-[11px] text-[var(--fg-3)]">
              {gib(hw.ram_used)} / {gib(hw.ram_total)} GiB
            </span>
          </CardHeader>
          <CardContent className="space-y-2 pt-0">
            <div className="flex h-2.5 gap-px overflow-hidden rounded-sm bg-[var(--hosohoso-800)]">
              {ramSegs.map((s) => (
                <span
                  key={s[0]}
                  style={{
                    width: `${clamp(((s[2] || 0) / T) * 100, 0, 100)}%`,
                    background: s[1],
                  }}
                />
              ))}
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px]">
              {ramSegs.map((s) => (
                <span key={s[0]} className="text-[var(--fg-3)]">
                  <i
                    className="mr-1 inline-block h-2 w-2 rounded-[2px]"
                    style={{ background: s[1] }}
                  />
                  {s[0]}{" "}
                  <b className="font-medium text-[var(--fg-2)]">
                    {gib(s[2])} GiB
                  </b>
                </span>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
      <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono text-[11px] text-[var(--fg-3)]">
        {num(hw.disk_read_mb) ? (
          <span>
            disk read{" "}
            <b className="font-medium text-[var(--fg-2)]">
              {fmt(hw.disk_read_mb, 1)} MB/s
            </b>
          </span>
        ) : null}
        {num(eng.expert_slots) && num(eng.expert_total) ? (
          <span>
            experts in VRAM{" "}
            <b className="font-medium text-[var(--fg-2)]">
              {fmt(eng.expert_slots)} / {fmt(eng.expert_total)}
            </b>
          </span>
        ) : null}
        {st.driver ? (
          <span>
            driver{" "}
            <b className="font-medium text-[var(--fg-2)]">{st.driver}</b>
            {st.cuda ? ` - CUDA ${st.cuda}` : ""}
          </span>
        ) : null}
        {eng.version ? (
          <span>
            HosoHoso{" "}
            <b className="font-medium text-[var(--fg-2)]">{eng.version}</b>
          </span>
        ) : null}
      </div>
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return (
    <div className="py-10 text-center text-sm text-[var(--fg-3)]">{text}</div>
  );
}

function LogsPane({
  logs,
  status,
  filter,
  setFilter,
}: {
  logs: LogLine[];
  status: string;
  filter: "all" | "warn";
  setFilter: (f: "all" | "warn") => void;
}) {
  const [follow, setFollow] = useState(true);
  const viewportRef = useRef<HTMLDivElement>(null);
  const shown = logs.filter(
    (l) => filter === "all" || l.lvl === "warn" || l.lvl === "err",
  );
  useEffect(() => {
    if (follow && viewportRef.current)
      viewportRef.current.scrollTop = viewportRef.current.scrollHeight;
  }, [logs, follow, filter]);
  const statusText: Record<string, string> = {
    connecting: "Connecting",
    locked: "API key required",
    live: "Live",
    offline: "Disconnected; retrying",
  };
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center justify-between pb-2">
        <div className="flex items-center gap-2">
          <span
            className={cn(
              "inline-block h-1.5 w-1.5 rounded-full",
              status === "live" ? "bg-[var(--ok)]" : "bg-[var(--warn)]",
            )}
          />
          <span className="font-mono text-[11px] text-[var(--fg-3)]">
            {statusText[status] || status}
          </span>
          <span className="font-mono text-[11px] text-[var(--fg-3)]">
            - {shown.length} lines
          </span>
        </div>
        <div className="flex items-center gap-1 text-xs">
          <Button
            size="sm"
            variant={filter === "all" ? "secondary" : "ghost"}
            className="h-7 px-2 text-xs"
            onClick={() => setFilter("all")}
          >
            All
          </Button>
          <Button
            size="sm"
            variant={filter === "warn" ? "secondary" : "ghost"}
            className="h-7 px-2 text-xs"
            onClick={() => setFilter("warn")}
          >
            Warnings
          </Button>
          {!follow ? (
            <Button
              size="sm"
              variant="outline"
              className="h-7 px-2 text-xs"
              onClick={() => {
                setFollow(true);
                if (viewportRef.current)
                  viewportRef.current.scrollTop = viewportRef.current.scrollHeight;
              }}
            >
              Jump to latest
            </Button>
          ) : null}
        </div>
      </div>
      <div
        ref={viewportRef}
        role="log"
        aria-live="off"
        tabIndex={0}
        onScroll={(e) => {
          const el = e.currentTarget;
          setFollow(el.scrollHeight - el.scrollTop - el.clientHeight < 12);
        }}
        className="min-h-0 flex-1 overflow-auto rounded-md border border-[var(--line-soft)] bg-[rgba(14,17,20,.6)] p-2 font-mono text-[12px] leading-relaxed outline-none"
      >
        {shown.length ? (
          shown.map((l, i) => (
            <div
              key={`${l.id ?? i}-${l.t ?? ""}`}
              className="grid grid-cols-[4.8rem_2.5rem_1fr] gap-2 rounded px-1 hover:bg-white/[0.025]"
            >
              <span className="text-[var(--fg-3)]">
                {num(l.t) ? clock(l.t * 1000) : "--:--:--"}
              </span>
              <span
                className={cn(
                  "uppercase",
                  l.lvl === "err"
                    ? "text-[var(--err)]"
                    : l.lvl === "warn"
                      ? "text-[var(--warn)]"
                      : "text-[var(--fg-3)]",
                )}
              >
                {l.src || "srv"}
              </span>
              <span
                className={cn(
                  "whitespace-pre-wrap break-words",
                  l.lvl === "err"
                    ? "text-[#f08ca2]"
                    : l.lvl === "warn"
                      ? "text-[var(--warn)]"
                      : "text-[var(--fg-2)]",
                )}
              >
                {l.msg || ""}
              </span>
            </div>
          ))
        ) : (
          <div className="py-8 text-center text-[var(--fg-3)]">
            {logs.length ? "No warning lines." : "No log lines yet."}
          </div>
        )}
      </div>
    </div>
  );
}

function SupportDialog() {
  const link = (href: string, name: string, note: string) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="flex items-center justify-between gap-3 rounded-md border border-[var(--line)] px-3 py-2.5 transition-colors hover:border-[var(--accent-line)]"
    >
      <span>
        <b className="block text-sm font-medium text-[var(--fg)]">{name}</b>
        <span className="text-xs text-[var(--fg-3)]">{note}</span>
      </span>
      <ExternalLink className="h-4 w-4 shrink-0 text-[var(--fg-3)]" />
    </a>
  );
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button variant="ghost" size="icon" title="Support HosoHoso" aria-label="Support HosoHoso">
          <Heart className="h-4 w-4" />
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Support HosoHoso</DialogTitle>
          <DialogDescription>
            HosoHoso is free and MIT licensed. Sponsorship pays for the tokens behind its
            development and for time on more hardware to test on.
          </DialogDescription>
        </DialogHeader>
        <div className="space-y-2">
          {link("https://github.com/sponsors/jesdga95", "GitHub Sponsors", "monthly or one-time")}
          {link("https://ko-fi.com/jesdga", "Ko-fi", "one-time")}
          {link("https://paypal.me/jesdga", "PayPal", "one-time")}
        </div>
        <p className="text-xs text-[var(--fg-3)]">
          No money needed to help: a{" "}
          <a
            className="text-[var(--accent)] underline underline-offset-2"
            href="https://github.com/sixtysixx/HosoHoso/blob/main/docs/community.md"
            target="_blank"
            rel="noopener noreferrer"
          >
            community benchmark run
          </a>{" "}
          from your hardware helps too.
        </p>
      </DialogContent>
    </Dialog>
  );
}

function TotalsDialog({ totals }: { totals: any }) {
  return (
    <Dialog>
      <DialogTrigger asChild>
        <Button
          variant="ghost"
          size="sm"
          className="h-7 px-2 font-mono text-[11px] text-[var(--fg-3)]"
          title="Pricing and totals"
        >
          {num(totals.requests)
            ? `${num(totals.cost_usd) && totals.cost_usd > 0 ? `${usd(totals.cost_usd)} - ` : ""}${fmt(totals.requests)} requests - ${big(totals.prompt)} prompt - ${big(totals.written)} output`
            : "Totals"}
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Session totals</DialogTitle>
          <DialogDescription>
            Since {totals.since ? new Date(totals.since * 1000).toLocaleString() : "-"}.
            {num(totals.cost_usd) && totals.cost_usd > 0
              ? ` Estimated cost ${usd(totals.cost_usd)} at configured API prices.`
              : " No API pricing is configured."}
          </DialogDescription>
        </DialogHeader>
        <div className="grid grid-cols-2 gap-3 font-mono text-xs">
          {[
            ["Requests", fmt(totals.requests)],
            ["Prompt tokens", fmt(totals.prompt)],
            ["Reused tokens", fmt(totals.reused)],
            ["Written tokens", fmt(totals.written)],
            ["Prompt time", dur(totals.prompt_ms)],
            ["Decode time", dur(totals.decode_ms)],
            ["Input $/M", fmt(totals.cost_input_per_million, 2)],
            ["Output $/M", fmt(totals.cost_output_per_million, 2)],
          ].map(([k, v]) => (
            <div key={k} className="rounded-md border border-[var(--line-soft)] p-2.5">
              <div className="text-[var(--fg-3)]">{k}</div>
              <div className="mt-0.5 text-sm text-[var(--fg)]">{v}</div>
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}

export function App() {
  const [M, setM] = useState<any>(null);
  const [apiKey, setApiKey] = useState(
    () => {
      try {
        return sessionStorage.getItem("hosohoso.key") || "";
      } catch {
        return "";
      }
    },
  );
  const [keyDraft, setKeyDraft] = useState("");
  const [nonce, setNonce] = useState(0);
  const [auth, setAuth] = useState(false);
  const [stateStatus, setStateStatus] = useState("connecting");
  const [logStatus, setLogStatus] = useState("connecting");
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [logFilter, setLogFilter] = useState<"all" | "warn">("all");
  const [tab, setTab] = useState("requests");
  const [smooth, setSmooth] = useState(() => {
    try {
      return sessionStorage.getItem("hosohoso.smooth") !== "0";
    } catch {
      return true;
    }
  });
  const [pending, setPending] = useState<any>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const lastLog = useRef<number | null>(null);
  const logInstance = useRef<string | null>(null);
  const isMonitor =
    location.pathname.replace(/\/+$/, "").endsWith("/api-monitor") ||
    location.pathname.replace(/\/+$/, "").endsWith("/monitor");

  const statePath = useCallback(() => "api/state/stream", []);
  useStream(statePath, (data) => {
    if (data && typeof data === "object" && ("live" in data || "engine" in data)) {
      setM(data);
      setAuth(false);
    }
  }, (status) => {
    setStateStatus(status);
    if (status === "locked" || status === "offline") {
      if (status === "locked") setAuth(true);
      setM(null);
    }
  }, apiKey, nonce);

  const logsPath = useCallback(
    () =>
      "api/logs/stream" +
      (lastLog.current === null
        ? ""
        : `?after=${lastLog.current}&instance=${encodeURIComponent(logInstance.current || "")}`),
    [],
  );
  useStream(logsPath, (data) => {
    const reset =
      data?.reset || (logInstance.current !== null && logInstance.current !== data?.instance_id);
    if (reset) {
      setLogs([]);
      lastLog.current = null;
    }
    logInstance.current = data?.instance_id ?? null;
    const add: LogLine[] = [];
    if (data?.dropped)
      add.push({
        t: Date.now() / 1000,
        src: "srv",
        lvl: "warn",
        msg: "Some log lines were dropped from the server buffer.",
      });
    const fresh = (data?.lines || []).filter(
      (line: LogLine) => lastLog.current === null || (line.id ?? 0) > lastLog.current,
    );
    add.push(...fresh);
    if (add.length)
      setLogs((prev) => [...prev, ...add].slice(-MAXLOG));
    lastLog.current = data?.next ?? lastLog.current;
  }, setLogStatus, apiKey, nonce);

  useEffect(() => {
    if (!pending || !M) return;
    const models: any[] = M.models || [];
    const m = models.find((x) => x.id === pending.id);
    const v = m?.status?.value ?? m?.status ?? null;
    // a model row that is gone has nothing left to wait for; without this a load whose model vanished keeps
    // `pending` set forever, and `control` blocks every later load/unload while it is
    const done = !m ||
      (pending.path === "v1/unload"
        ? v !== "loaded"
        : v === "loading" || (v === "loaded" && !m?.asleep)) || pending.ok;
    if (done) setPending(null);
  }, [M, pending]);

  const control = (path: string, id: string) => {
    if (pending) return;
    const p = { path, id, ok: false };
    setPending(p);
    fetch(path, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}),
      },
      body: JSON.stringify({ model: id }),
    })
      .then(async (r) => {
        if (!r.ok) {
          const j = await r.json().catch(() => null);
          throw new Error(j?.error?.message || `HTTP ${r.status}`);
        }
        setPending((cur: any) => (cur === p || cur?.path === p.path ? { ...cur, ok: true } : cur));
      })
      .catch((e) => {
        setPending(null);
        setFailed(`${path === "v1/load" ? "Load" : "Unload"} failed: ${e.message}`);
        setTimeout(() => setFailed(null), 8000);
      });
  };

  const live = M?.live || {};
  const models: any[] = useMemo(() => {
    const list = M?.models;
    if (Array.isArray(list) && list.length) return list;
    if (M?.engine?.model) {
      const st = live.state === "unloaded" ? "unloaded" : live.state === "loading" ? "loading" : "loaded";
      return [{ id: M.engine.model, status: { value: st } }];
    }
    return [];
  }, [M, live.state]);
  const current =
    models.find((m) => m.status?.value === "loaded" && !m.asleep) ||
    models.find((m) => m.status?.value === "loaded") ||
    models.find((m) => m.status?.value === "loading") ||
    models[0];
  const unloadable =
    live.state !== "loading"
      ? models.find((m) => m.status?.value === "loaded" && !m.asleep) ||
        models.find((m) => m.status?.value === "loaded" && m.parked_mib == null)
      : null;
  const [word, note] = stateWord(live, stateLabel[live.state] || live.state || "Connecting");
  const latestLog = logs[logs.length - 1];
  const totals = M?.totals || {};
  const startup = M?.startup;
  const progress =
    startup && num(startup.checked) && num(startup.total) && startup.total > 0
      ? (startup.checked / startup.total) * 100
      : null;

  const toggleSmooth = () => {
    setSmooth((s) => {
      const next = !s;
      try {
        sessionStorage.setItem("hosohoso.smooth", next ? "1" : "0");
      } catch {
        /* storage may be disabled */
      }
      return next;
    });
  };

  const submitKey = (e: React.FormEvent) => {
    e.preventDefault();
    const key = keyDraft.trim();
    try {
      sessionStorage.setItem("hosohoso.key", key);
    } catch {
      /* storage may be disabled */
    }
    lastLog.current = null;
    logInstance.current = null;
    setLogs([]);
    setApiKey(key);
    setNonce((n) => n + 1);
  };

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center gap-4 border-b border-[var(--line)] bg-[rgba(14,17,20,.92)] px-4 backdrop-blur">
        <a href="/" className="flex shrink-0 items-center gap-2">
          <img src="web/mark.svg" alt="" className="h-5 w-5" />
          <span className="text-sm font-semibold tracking-tight">HosoHoso</span>
        </a>
        <div className="flex min-w-0 items-center gap-2">
          <span className="text-[var(--fg-3)]">/</span>
          {models.length > 0 ? (
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-8 min-w-0 gap-1.5 px-2 font-mono text-[13px]"
                >
                  <span className="truncate">{current?.id || M?.engine?.model || "model"}</span>
                  <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--fg-3)]" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="start">
                <DropdownMenuLabel>Models</DropdownMenuLabel>
                {models.map((m) => {
                  const v = m.status?.value || "unloaded";
                  const label =
                    m.status?.label ||
                    (v === "loaded" ? (m.asleep ? "asleep" : "loaded") : v);
                  return (
                    <DropdownMenuItem
                      key={m.id}
                      checked={m.id === current?.id}
                      note={label}
                      disabled={pending != null || v === "loading"}
                      onSelect={() => {
                        if (v !== "loaded" && v !== "loading") control("v1/load", m.id);
                      }}
                    >
                      {m.id}
                    </DropdownMenuItem>
                  );
                })}
              </DropdownMenuContent>
            </DropdownMenu>
          ) : (
            <span className="truncate font-mono text-[13px] text-[var(--fg-3)]">
              {live.state || "connecting"}
            </span>
          )}
          {unloadable ? (
            <Button
              variant="outline"
              size="sm"
              className="h-7 px-2 text-[11px]"
              disabled={pending != null}
              onClick={() => control("v1/unload", pending?.id || unloadable.id)}
            >
              {pending?.path === "v1/unload" ? "Unloading..." : "Unload"}
            </Button>
          ) : null}
        </div>
        <div className="ml-auto flex items-center gap-3">
          {failed ? (
            <Badge variant="destructive">{failed}</Badge>
          ) : null}
          <div className="flex items-center gap-2">
            <span
              className={cn(
                "inline-block h-2 w-2 rounded-full",
                live.state === "generating" || live.state === "reading"
                  ? "animate-pulse bg-[#a78bfa]"
                  : live.state === "idle"
                    ? "bg-[var(--ok)]"
                    : live.state === "unloaded" || stateStatus !== "live"
                      ? "bg-[var(--hosohoso-500)]"
                      : "bg-[var(--warn)]",
              )}
            />
            <span
              className="text-xs font-medium text-[var(--fg-2)]"
              title={note || undefined}
            >
              {stateStatus === "locked"
                ? "Locked"
                : stateStatus === "offline" && !M
                  ? "Offline"
                  : live.state === "loading" && num(live.load)
                    ? `Loading ${Math.round(live.load)}%`
                    : word}
            </span>
          </div>
          {progress != null ? (
            <div className="hidden w-28 items-center gap-2 sm:flex">
              <Progress value={progress} />
              <span className="font-mono text-[10px] text-[var(--fg-3)]">
                {startup.checked}/{startup.total}
              </span>
            </div>
          ) : null}
          {apiKey ? (
            <span className="hidden items-center gap-1 font-mono text-[11px] text-[var(--fg-3)] sm:inline-flex">
              <KeyRound className="h-3 w-3" /> key
            </span>
          ) : null}
          <span className="hidden font-mono text-[11px] text-[var(--fg-3)] md:inline">
            {location.host}
          </span>
        </div>
      </header>

      {auth ? (
        <form
          onSubmit={submitKey}
          className="flex flex-wrap items-center justify-center gap-2 border-b border-[var(--line)] bg-[var(--hosohoso-900)] px-4 py-3"
        >
          <label htmlFor="key" className="text-xs text-[var(--fg-2)]">
            API key
          </label>
          <Input
            id="key"
            type="password"
            autoComplete="off"
            placeholder="Required by this server"
            value={keyDraft}
            onChange={(e) => setKeyDraft(e.target.value)}
            className="h-8 w-64"
          />
          <Button type="submit" size="sm">
            Connect
          </Button>
        </form>
      ) : null}

      {isMonitor ? (
        <RequestMonitor apiKey={apiKey} onLocked={() => setAuth(true)} />
      ) : M ? (
        <>
          <Hero M={M} smooth={smooth} />
          <main className="flex min-h-0 flex-1 flex-col px-4 py-4">
            <Tabs value={tab} onValueChange={setTab} className="flex min-h-0 flex-1 flex-col">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <TabsList className="h-auto">
                  <TabsTrigger value="requests">
                    Requests
                    {live.queued ? (
                      <span className="ml-1.5 rounded bg-[rgba(233,195,65,.16)] px-1.5 font-mono text-[10px] text-[var(--warn)]">
                        {live.queued}
                      </span>
                    ) : null}
                  </TabsTrigger>
                  <TabsTrigger value="slots">
                    Slots
                    {live.slots?.total ? (
                      <span className="ml-1.5 font-mono text-[10px] text-[var(--fg-3)]">
                        {live.slots.active || 0}/{live.slots.total}
                      </span>
                    ) : null}
                  </TabsTrigger>
                  <TabsTrigger value="hardware">Hardware</TabsTrigger>
                  <TabsTrigger value="logs">
                    Logs
                    {logs.length ? (
                      <span className="ml-1.5 font-mono text-[10px] text-[var(--fg-3)]">
                        {logs.length}
                      </span>
                    ) : null}
                  </TabsTrigger>
                </TabsList>
                <div className="flex items-center gap-2 pb-1">
                  <Button
                    size="sm"
                    variant={smooth ? "outline" : "ghost"}
                    className="h-7 rounded-full px-3 text-xs"
                    aria-pressed={smooth}
                    title="Toggle chart curve smoothing"
                    onClick={toggleSmooth}
                  >
                    <Activity className="h-3.5 w-3.5" />
                    Smooth
                  </Button>
                </div>
              </div>

              <TabsContent value="requests" className="mt-4">
                <RequestsPane M={M} onTab={setTab} />
              </TabsContent>
              <TabsContent value="slots" className="mt-4">
                <SlotsPane M={M} smooth={smooth} />
              </TabsContent>
              <TabsContent value="hardware" className="mt-4">
                <HwPane M={M} smooth={smooth} />
              </TabsContent>
              <TabsContent value="logs" className="mt-4 h-[calc(100vh-14rem)] min-h-[22rem]">
                <LogsPane
                  logs={logs}
                  status={logStatus}
                  filter={logFilter}
                  setFilter={setLogFilter}
                />
              </TabsContent>
            </Tabs>
          </main>
        </>
      ) : stateStatus === "locked" ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center text-sm text-[var(--fg-3)]">
          <KeyRound className="h-5 w-5" />
          Enter the API key above to connect.
        </div>
      ) : stateStatus === "offline" ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-2 text-center text-sm text-[var(--fg-3)]">
          <RefreshCw className="h-5 w-5" />
          Server is offline. Retrying...
        </div>
      ) : (
        <div className="flex flex-1 items-center justify-center text-sm text-[var(--fg-3)]">
          <CircleDot className="mr-2 h-4 w-4 animate-pulse" /> Connecting...
        </div>
      )}

      <footer className="sticky bottom-0 z-20 flex h-9 shrink-0 items-center gap-2 border-t border-[var(--line)] bg-[rgba(14,17,20,.94)] px-3 backdrop-blur">
        <button
          type="button"
          onClick={() => setTab("logs")}
          title="Open the logs"
          className="flex min-w-0 flex-1 items-center gap-2 truncate text-left font-mono text-[11px] text-[var(--fg-3)] hover:text-[var(--fg-2)]"
        >
          <Terminal className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">
            {latestLog
              ? `${num(latestLog.t) ? clock(latestLog.t * 1000) : ""}  ${latestLog.src || "srv"}  ${latestLog.msg || ""}`
              : logStatus === "live"
                ? "No log lines yet."
                : logStatus === "locked"
                  ? "API key required for logs"
                  : "Waiting for logs..."}
          </span>
        </button>
        <TotalsDialog totals={totals} />
        <Button asChild variant="ghost" size="sm" className="h-7 px-2 text-[11px]">
          <a href="api-monitor" title="Every request with its input, answer and reasoning">
            Requests
          </a>
        </Button>
        <SupportDialog />
      </footer>
    </div>
  );
}
