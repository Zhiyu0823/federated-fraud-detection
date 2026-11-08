import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export const FRAUD_COLOR = "#B42318";
export const LEGITIMATE_COLOR = "#2F8F83";

function CoefficientTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">{row.feature}</div>
      <div>
        Coefficient: <strong>{row.coefficient.toFixed(4)}</strong>
      </div>
      <div>{row.coefficient >= 0 ? "Positive: increases" : "Negative: decreases"} fraud log-odds as the value increases</div>
    </div>
  );
}

// Diverging bar chart centred at zero. `features` must already be ranked
// by absolute coefficient; the sign is kept so direction stays visible.
export default function CoefficientChart({ features, limit = 10 }) {
  const top = features.slice(0, limit);
  const extent = Math.max(...top.map((row) => Math.abs(row.coefficient)), 0.001);
  const bound = Math.ceil(extent * 2) / 2; // symmetric, rounded to 0.5

  return (
    <ResponsiveContainer width="100%" height={Math.max(top.length * 32 + 60, 200)}>
      <BarChart data={top} layout="vertical" margin={{ top: 10, right: 30, left: 10, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" horizontal={false} />
        <XAxis
          type="number"
          domain={[-bound, bound]}
          tickFormatter={(v) => v.toFixed(1)}
          tick={{ fontSize: 11 }}
          label={{ value: "Coefficient (effect on log-odds)", position: "insideBottom", offset: -14, style: { fontSize: 12 } }}
        />
        <YAxis type="category" dataKey="feature" width={60} tick={{ fontSize: 11 }} />
        <Tooltip content={<CoefficientTooltip />} cursor={{ fill: "rgba(15, 39, 66, 0.04)" }} />
        <ReferenceLine x={0} stroke="#0F2742" strokeWidth={1} />
        <Bar dataKey="coefficient" name="Coefficient" isAnimationActive={false}>
          {top.map((row) => (
            <Cell key={row.feature} fill={row.coefficient >= 0 ? FRAUD_COLOR : LEGITIMATE_COLOR} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
