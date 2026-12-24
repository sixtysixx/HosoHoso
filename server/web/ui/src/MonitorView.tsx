import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowLeft, RefreshCw, Search, Trash2 } from "lucide-react";

import { Badge } from "./components/ui/badge";
import { Button } from "./components/ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "./components/ui/card";
import { Input } from "./components/ui/input";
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

type Props = {
  apiKey: string;
  onLocked: () => void;
};

const live = (r: any) => r?.finished_at == null;
const num = (v: unknown): v is number =>
  typeof v === "number" && Number.isFinite(v);
const int = (n: unknown) =>
  num(n) ? n.toLocaleString("en-US") : "-";
const secs = (n: unknown) => {
  if (!num(n)) return "-";
  if (n < 1) return `${Math.round(n * 1000)} ms`;
  if (n < 60) return `${n.toFixed(2)} s`;
  return `${(n / 60).toFixed(1)} min`;
};
const when = (t: unknown) =>
  num(t) ? new Date(t * 1000).toLocaleTimeString([], { hour12: false }) : "-";

function counts(r: any) {
  const u = r?.usage || {};
  const t = r?.timings || {};
  const cache =
    t.cache_n ??
    u.prompt_tokens_details?.cached_tokens ??
    u.cache_read_input_tokens ??
    0;
  return {
    prompt: u.prompt_tokens ?? u.input_tokens,
    cached: cache,
    out: u.completion_tokens ?? u.output_tokens,
    reasoning: u.completion_tokens_details?.reasoning_tokens,
    rate: t.predicted_per_second,
    read: num(t.prompt_ms) ? t.prompt_ms / 1000 : null,
  };
}

const stateVariant = (state: string): any =>
  state === "error"
    ? "destructive"
    : live({ finished_at: state === "completed" ? 1 : null })
      ? "warn"
      : "ok";

function Empty({ text }: { text: string }) {
  return (
    <div className="py-10 text-center text-sm text-[var(--fg-3)]">{text}</div>
  );
}

function TextBlock({
  value,
  empty,
  truncated,
}: {
  value?: string;
  empty: string;
  truncated?: boolean;
}) {
  if (!value)
    return (
      <div className="rounded-md border border-[var(--line-soft)] px-3 py-8 text-center text-sm text-[var(--fg-3)]">
        {empty}
      </div>
    );
  return (
    <div>
      {truncated ? (
        <div className="mb-2 font-mono text-[11px] text-[var(--warn)]">
          This field was cut at the monitor's size limit.
        </div>
      ) : null}
      <ScrollArea className="max-h-[52vh] rounded-md border border-[var(--line-soft)] bg-[rgba(14,17,20,.55)]">
        <pre className="whitespace-pre-wrap break-words p-3 font-mono text-[12px] leading-relaxed text-[var(--fg-2)]">
          {value}
        </pre>
      </ScrollArea>
    </div>
  );
}

function Detail({ detail }: { detail: any }) {
  if (!detail)
    return (
      <Card className="shadow-none">
        <CardContent>
          <Empty text="Select a request to read its input, answer and reasoning." />
        </CardContent>
      </Card>
    );
  const c = counts(detail);
  const t = detail.timings || {};
  const u = detail.usage || {};
  return (
    <Card className="min-w-0 shadow-none">
      <CardHeader className="flex-row flex-wrap items-start justify-between gap-2 border-b border-[var(--line-soft)] py-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono text-sm text-[var(--fg)]">
              {detail.id}
            </span>
            <Badge variant={stateVariant(detail.state)}>
              {detail.state || "running"}
            </Badge>
          </div>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[11px] text-[var(--fg-3)]">
            <span>{detail.path || "-"}</span>
            <span>{detail.model || "-"}</span>
            <span>{when(detail.started_at)}</span>
            <span>{secs(detail.wallclock_s)}</span>
            {detail.http_status != null ? (
              <span>HTTP {detail.http_status}</span>
            ) : null}
            {detail.stream ? <span>stream</span> : null}
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-4 p-3">
        {detail.error ? (
          <div className="rounded-md border border-[rgba(217,58,91,.4)] bg-[rgba(217,58,91,.08)] px-3 py-2 text-sm text-[#f08ca2]">
            {detail.error}
          </div>
        ) : null}

        <div className="grid grid-cols-2 gap-2 font-mono text-[11px] sm:grid-cols-4">
          {[
            ["prompt", int(c.prompt)],
            ["cached", int(c.cached)],
            ["output", int(c.out)],
            ["tok/s", num(c.rate) ? c.rate.toFixed(1) : "-"],
            ["read", secs(c.read)],
            ["first token", secs(detail.first_token_s)],
            ["thinking", int(c.reasoning ?? t.reasoning_tokens)],
            ["total tokens", int(u.total_tokens)],
          ].map(([k, v]) => (
            <div
              key={k}
              className="rounded-md border border-[var(--line-soft)] px-2 py-1.5"
            >
              <div className="text-[var(--fg-3)]">{k}</div>
              <div className="mt-0.5 text-xs text-[var(--fg)]">{v}</div>
            </div>
          ))}
        </div>

        <Tabs defaultValue="input">
          <TabsList className="w-full justify-start overflow-x-auto">
            <TabsTrigger value="input">Input</TabsTrigger>
            <TabsTrigger value="output">Answer</TabsTrigger>
            <TabsTrigger value="reasoning">Reasoning</TabsTrigger>
            <TabsTrigger value="tools">
              Tools
              {Array.isArray(detail.tools) && detail.tools.length
                ? ` (${detail.tools.length})`
                : ""}
            </TabsTrigger>
            <TabsTrigger value="response">Raw</TabsTrigger>
          </TabsList>
          <TabsContent value="input" className="mt-3">
            <TextBlock
              value={detail.input}
              empty="No input was recorded."
              truncated={detail.input_truncated}
            />
          </TabsContent>
          <TabsContent value="output" className="mt-3">
            <TextBlock
              value={detail.output}
              empty="No answer was recorded."
              truncated={detail.output_truncated}
            />
          </TabsContent>
          <TabsContent value="reasoning" className="mt-3">
            <TextBlock
              value={detail.reasoning}
              empty="No reasoning was recorded."
              truncated={detail.reasoning_truncated}
            />
          </TabsContent>
          <TabsContent value="tools" className="mt-3 space-y-3">
            {Array.isArray(detail.tool_calls) && detail.tool_calls.length ? (
              <div>
                <div className="mb-2 text-xs font-medium uppercase tracking-[0.1em] text-[var(--fg-2)]">
                  Tool calls
                </div>
                <div className="space-y-2">
                  {detail.tool_calls.map((call: any, i: number) => (
                    <div
                      key={call.id || i}
                      className="rounded-md border border-[var(--line-soft)] p-2.5 font-mono text-xs"
                    >
                      <div className="text-[var(--fg)]">
                        {call.name || call.function?.name || "call"}
                      </div>
                      <pre className="mt-1 whitespace-pre-wrap break-words text-[11px] text-[var(--fg-2)]">
                        {call.arguments ||
                          call.function?.arguments ||
                          JSON.stringify(call, null, 2)}
                      </pre>
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
            {Array.isArray(detail.tools) && detail.tools.length ? (
              <div>
                <div className="mb-2 text-xs font-medium uppercase tracking-[0.1em] text-[var(--fg-2)]">
                  Offered tools
                </div>
                <div className="space-y-2">
                  {detail.tools.map((tool: any) => (
                    <div
                      key={tool.name}
                      className="rounded-md border border-[var(--line-soft)] p-2.5"
                    >
                      <div className="font-mono text-xs text-[var(--fg)]">
                        {tool.name}
                      </div>
                      {tool.description ? (
                        <div className="mt-0.5 text-xs text-[var(--fg-3)]">
                          {tool.description}
                        </div>
                      ) : null}
                      {Array.isArray(tool.params) && tool.params.length ? (
                        <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[10px]">
                          {tool.params.map((p: any) => (
                            <span
                              key={p.name}
                              title={p.description}
                              className="rounded border border-[var(--line-soft)] px-1.5 py-0.5 text-[var(--fg-3)]"
                            >
                              {p.name}
                              {p.type ? `: ${p.type}` : ""}
                              {p.required ? " *" : ""}
                            </span>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  ))}
                </div>
              </div>
            ) : null}
            {!detail.tools?.length && !detail.tool_calls?.length ? (
              <TextBlock empty="This request offered no tools and made no tool calls." />
            ) : null}
          </TabsContent>
          <TabsContent value="response" className="mt-3">
            <TextBlock
              value={detail.response}
              empty="No raw response was recorded."
              truncated={detail.response_truncated}
            />
          </TabsContent>
        </Tabs>
      </CardContent>
    </Card>
  );
}

export function RequestMonitor({ apiKey, onLocked }: Props) {
  const [data, setData] = useState<any>({
    requests: [],
    in_flight: 0,
    capacity: 0,
  });
  const [selected, setSelected] = useState<string | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [version, setVersion] = useState(0);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<"all" | "active" | "error">("all");
  const [error, setError] = useState<string | null>(null);
  const [detailError, setDetailError] = useState<string | null>(null);

  const headers = useCallback(
    (): HeadersInit =>
      apiKey ? { Authorization: `Bearer ${apiKey}` } : {},
    [apiKey],
  );

  useEffect(() => {
    let stopped = false;
    const load = async () => {
      try {
        const r = await fetch("api/monitor", {
          cache: "no-store",
          headers: headers(),
        });
        if (r.status === 401) {
          onLocked();
          return;
        }
        const body = await r.json();
        if (!r.ok) throw new Error(body?.error?.message || `HTTP ${r.status}`);
        if (!stopped) {
          setData(body || { requests: [] });
          setError(null);
          setVersion((v) => v + 1);
        }
      } catch (e: any) {
        if (!stopped) setError(e?.message || "Request monitor is offline");
      }
    };
    load();
    const timer = setInterval(load, 2000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [headers, onLocked]);

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      setDetailError(null);
      return;
    }
    let stopped = false;
    (async () => {
      try {
        const r = await fetch(
          `api/monitor?id=${encodeURIComponent(selected)}`,
          { cache: "no-store", headers: headers() },
        );
        if (r.status === 401) {
          onLocked();
          return;
        }
        const body = await r.json();
        if (!r.ok) throw new Error(body?.error?.message || `HTTP ${r.status}`);
        if (!stopped) {
          setDetail(body);
          setDetailError(null);
        }
      } catch (e: any) {
        if (!stopped) setDetailError(e?.message || "Could not load the request");
      }
    })();
    return () => {
      stopped = true;
    };
  }, [selected, version, headers, onLocked]);

  const requests: any[] = data.requests || [];
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return requests.filter((r) => {
      const matches =
        `${r.id} ${r.path || ""} ${r.model || ""}`.toLowerCase().includes(q);
      if (!matches) return false;
      if (filter === "active") return live(r);
      if (filter === "error") return r.state === "error";
      return true;
    });
  }, [requests, query, filter]);

  const nAll = requests.length;
  const nActive = requests.filter(live).length;
  const nError = requests.filter((r) => r.state === "error").length;

  const clearAll = async () => {
    try {
      await fetch("api/monitor/clear", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...headers() },
        body: "{}",
      });
      setSelected(null);
      setDetail(null);
      setVersion((v) => v + 1);
    } catch {
      /* the next poll keeps the list current */
    }
  };

  return (
    <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-medium">Request monitor</h1>
          <p className="text-xs text-[var(--fg-3)]">
            Recent API requests with their input, answer, reasoning and timings.
            {data.capacity
              ? ` ${nAll} of ${data.capacity} kept.`
              : ""}
            {nActive ? ` ${nActive} in flight.` : ""}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setVersion((v) => v + 1)}
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </Button>
          <Button
            variant="outline"
            size="sm"
            disabled={!nAll}
            onClick={clearAll}
            title="Clear finished requests"
          >
            <Trash2 className="h-3.5 w-3.5" /> Clear
          </Button>
          <Button asChild variant="outline" size="sm">
            <a href="/">
              <ArrowLeft className="h-3.5 w-3.5" /> Console
            </a>
          </Button>
        </div>
      </div>

      {error ? (
        <div className="mb-3 rounded-md border border-[rgba(217,58,91,.4)] bg-[rgba(217,58,91,.08)] px-3 py-2 text-sm text-[#f08ca2]">
          {error}
        </div>
      ) : null}

      <div className="grid min-w-0 gap-4 lg:grid-cols-[minmax(0,0.95fr)_minmax(0,1.25fr)]">
        <Card className="min-w-0 shadow-none">
          <CardHeader className="space-y-3 py-3">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--fg-3)]" />
              <Input
                type="search"
                autoComplete="off"
                aria-label="Filter requests"
                placeholder="Filter by id, path or model"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="h-8 pl-8 text-xs"
              />
            </div>
            <div className="flex flex-wrap items-center gap-1 text-xs">
              {(
                [
                  ["all", "All", nAll],
                  ["active", "Active", nActive],
                  ["error", "Errors", nError],
                ] as const
              ).map(([value, label, count]) => (
                <Button
                  key={value}
                  size="sm"
                  variant={filter === value ? "secondary" : "ghost"}
                  className="h-7 px-2 text-xs"
                  onClick={() => setFilter(value)}
                >
                  {label}
                  {count ? (
                    <span className="font-mono text-[10px] text-[var(--fg-3)]">
                      {count}
                    </span>
                  ) : null}
                </Button>
              ))}
            </div>
          </CardHeader>
          <CardContent className="p-0">
            {shown.length ? (
              <div className="max-h-[62vh] overflow-auto">
                <Table>
                  <TableHeader>
                    <TableRow className="hover:bg-transparent">
                      <TableHead>#</TableHead>
                      <TableHead>Path</TableHead>
                      <TableHead>State</TableHead>
                      <TableHead className="text-right">tok</TableHead>
                      <TableHead className="text-right">tok/s</TableHead>
                      <TableHead className="text-right">Time</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {shown.map((r) => {
                      const c = counts(r);
                      return (
                        <TableRow
                          key={r.id}
                          onClick={() => setSelected(r.id)}
                          className={cn(
                            "cursor-pointer",
                            selected === r.id && "bg-[rgba(167,139,250,.08)]",
                          )}
                        >
                          <TableCell className="text-[var(--fg)]">
                            {r.id}
                          </TableCell>
                          <TableCell className="max-w-[9rem] truncate text-[var(--fg-2)]">
                            {r.path || "-"}
                          </TableCell>
                          <TableCell>
                            <Badge variant={stateVariant(r.state)}>
                              {r.state || "running"}
                            </Badge>
                          </TableCell>
                          <TableCell className="text-right text-[var(--fg-2)]">
                            {int(c.out)}
                          </TableCell>
                          <TableCell className="text-right">
                            {num(c.rate) ? c.rate.toFixed(1) : "-"}
                          </TableCell>
                          <TableCell className="text-right text-[var(--fg-3)]">
                            {when(r.started_at)}
                          </TableCell>
                        </TableRow>
                      );
                    })}
                  </TableBody>
                </Table>
              </div>
            ) : (
              <Empty
                text={
                  nAll
                    ? "No request matches."
                    : "No requests yet. Calls to the API show up here as they happen."
                }
              />
            )}
          </CardContent>
        </Card>

        <div className="min-w-0 space-y-2">
          {detailError ? (
            <div className="rounded-md border border-[rgba(217,58,91,.4)] bg-[rgba(217,58,91,.08)] px-3 py-2 text-sm text-[#f08ca2]">
              {detailError}
            </div>
          ) : null}
          <Detail detail={detail} />
        </div>
      </div>
    </main>
  );
}
