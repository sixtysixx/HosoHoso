import {
  AreaChart,
  AreaSeries,
  LinearAxisTickSeries,
  LinearXAxis,
  LinearYAxis,
} from "reaviz";

type TrendProps = {
  values: (number | null | undefined)[];
  color?: string;
  height?: number;
  smooth?: boolean;
  className?: string;
};

function pointsOf(values: (number | null | undefined)[], max = 48) {
  const list = values.map((v) => (typeof v === "number" && isFinite(v) ? v : 0));
  const step = Math.max(1, Math.ceil(list.length / max));
  const out: number[] = [];
  for (let i = 0; i < list.length; i += step) out.push(list[i]);
  if (list.length && out[out.length - 1] !== list[list.length - 1])
    out.push(list[list.length - 1]);
  return out.map((v) => Math.max(0, v));
}

export function TrendChart({
  values,
  color = "#a78bfa",
  height = 110,
  smooth = true,
  className,
}: TrendProps) {
  const points = pointsOf(values);
  if (points.length < 2) {
    return (
      <div
        className={className}
        data-smooth={smooth ? "on" : "off"}
        style={{ height, width: "100%" }}
      />
    );
  }
  const data = points.map((v, i) => ({ key: i, data: v }));
  const max = Math.max(1, ...points);
  return (
    <div
      className={className}
      data-smooth={smooth ? "on" : "off"}
      style={{ height, width: "100%", overflow: "hidden" }}
    >
      <AreaChart
        data={data as any}
        height={height}
        margins={[0, 0, 0, 0]}
        gridlines={null}
        xAxis={
          <LinearXAxis
            type="value"
            visibility="hidden"
            axisLine={null}
            tickSeries={<LinearAxisTickSeries label={null} line={null} />}
          />
        }
        yAxis={
          <LinearYAxis
            type="value"
            domain={[0, Math.ceil(max * 1.15)]}
            visibility="hidden"
            axisLine={null}
            tickSeries={<LinearAxisTickSeries label={null} line={null} />}
          />
        }
        series={
          <AreaSeries
            interpolation={smooth ? "smooth" : "linear"}
            colorScheme={[color] as any}
            animated={false}
          />
        }
      />
    </div>
  );
}
