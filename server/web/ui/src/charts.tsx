import { useEffect, useMemo, useRef } from "react";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";

type TrendProps = {
  values: (number | null | undefined)[];
  color?: string;
  height?: number;
  unit?: string;
  className?: string;
};

const STEP_SECONDS = 0.25;

function withAlpha(color: string, alpha: number) {
  const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(color.trim());
  if (!m) return color;
  const hex = m[1].length === 3 ? m[1].replace(/./g, (c) => c + c) : m[1];
  const n = parseInt(hex, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}

function fmtValue(v: number) {
  return Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
}

export function TrendChart({
  values,
  color = "#a78bfa",
  height = 110,
  unit = "tok/s",
  className,
}: TrendProps) {
  const host = useRef<HTMLDivElement | null>(null);
  const tip = useRef<HTMLDivElement | null>(null);
  const tipValue = useRef<HTMLSpanElement | null>(null);
  const tipAge = useRef<HTMLSpanElement | null>(null);
  const plot = useRef<uPlot | null>(null);
  const yMax = useRef(1);
  const dataRef = useRef<uPlot.AlignedData>([[0], [null]]);
  const unitRef = useRef(unit);
  unitRef.current = unit;

  const data = useMemo<uPlot.AlignedData>(() => {
    const ys = values.map((v) =>
      typeof v === "number" && isFinite(v) ? Math.max(0, v) : null,
    );
    yMax.current = Math.max(1, ...ys.filter((v): v is number => v !== null));
    const xs = ys.map((_, i) => i);
    return [xs, ys];
  }, [values]);
  dataRef.current = data;

  function placeTip(u: uPlot) {
    const el = tip.current;
    const valueEl = tipValue.current;
    const ageEl = tipAge.current;
    if (!el || !valueEl || !ageEl) return;
    const ys = dataRef.current[1] as (number | null)[];
    let i = u.cursor.idx;
    if (i == null && u.cursor.left != null && u.cursor.left >= 0) {
      const xv = u.posToVal(u.cursor.left, "x");
      if (Number.isFinite(xv)) i = Math.max(0, Math.min(ys.length - 1, Math.round(xv)));
    }
    if (i == null || i < 0 || i >= ys.length) {
      el.style.opacity = "0";
      return;
    }
    const v = ys[i];
    if (typeof v !== "number" || !isFinite(v)) {
      el.style.opacity = "0";
      return;
    }
    valueEl.textContent = `${fmtValue(v)} ${unitRef.current}`;
    const age = Math.max(0, Math.round((ys.length - 1 - i) * STEP_SECONDS));
    ageEl.textContent = age <= 0 ? "now" : `${age}s ago`;
    el.style.opacity = "1";
    const width = host.current?.clientWidth || 1;
    const tipWidth = el.offsetWidth || 120;
    const cursorLeft = u.cursor.left ?? 0;
    let left = cursorLeft + 10;
    if (left + tipWidth > width - 2) left = Math.max(2, cursorLeft - tipWidth - 10);
    el.style.left = `${left}px`;
  }

  useEffect(() => {
    const el = host.current;
    if (!el) return;
    if (tip.current) tip.current.style.opacity = "0";
    const opts: uPlot.Options = {
      width: Math.max(1, el.clientWidth),
      height,
      padding: [0, 0, 0, 0],
      cursor: {
        show: true,
        x: true,
        y: false,
        drag: { x: false, y: false },
        points: { show: true, size: 7, width: 1, stroke: color, fill: color },
      },
      legend: { show: false },
      select: { show: false, left: 0, top: 0, width: 0, height: 0 },
      scales: {
        x: { time: false, range: (_u, min, max) => [min, Math.max(max, min + 1)] },
        y: { range: () => [0, Math.ceil(yMax.current * 1.15)] },
      },
      axes: [
        {
          show: true,
          stroke: "#9aa4ad",
          font: "10px 'Geist Mono', ui-monospace, monospace",
          size: 16,
          gap: 3,
          grid: { show: false },
          ticks: { show: true, stroke: "#3a444d", width: 1, size: 3 },
          values: (_u, splits) => {
            const n = (dataRef.current[0] as number[]).length;
            return splits.map((s) => {
              const age = Math.max(0, Math.round((n - 1 - s) * STEP_SECONDS));
              return age <= 0 ? "now" : `-${age}s`;
            });
          },
        },
        {
          show: true,
          stroke: "#9aa4ad",
          font: "10px 'Geist Mono', ui-monospace, monospace",
          size: 30,
          gap: 3,
          grid: { show: true, stroke: "rgba(154,164,173,0.14)", width: 1 },
          ticks: { show: false },
          values: (_u, splits) => splits.map((v) => fmtValue(v)),
        },
      ],
      series: [
        {},
        {
          stroke: color,
          fill: withAlpha(color, 0.14),
          width: 1.6,
          points: { show: false },
          spanGaps: false,
          paths: uPlot.paths.spline ? uPlot.paths.spline() : undefined,
        },
      ],
      hooks: {
        setCursor: [(u) => placeTip(u)],
      },
    };
    const p = new uPlot(opts, dataRef.current, el);
    plot.current = p;
    const ro = new ResizeObserver(() => {
      const width = Math.max(1, el.clientWidth);
      if (width !== p.width) p.setSize({ width, height });
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      p.destroy();
      plot.current = null;
      if (tip.current) tip.current.style.opacity = "0";
    };
    // The chart is recreated only when its look changes; samples update below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [color, height]);

  useEffect(() => {
    const p = plot.current;
    if (!p) return;
    p.setData(data, true);
    if (p.cursor.idx != null) placeTip(p);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);

  return (
    <div
      className={className}
      style={{ position: "relative", height, width: "100%" }}
    >
      <div ref={host} style={{ height: "100%", width: "100%" }} />
      <div
        ref={tip}
        aria-hidden="true"
        className="pointer-events-none absolute z-10 whitespace-nowrap rounded-md px-2 py-1 font-mono text-[11px] font-semibold leading-4 opacity-0 transition-opacity duration-100"
        style={{
          left: 0,
          top: 4,
          color: "#111111",
          background: "#d4d4d8",
          border: "1px solid rgba(0,0,0,.25)",
          boxShadow: "0 2px 8px rgba(0,0,0,.35)",
        }}
      >
        <span ref={tipValue} />
        <span className="mx-1">-</span>
        <span ref={tipAge} />
      </div>
    </div>
  );
}
