import { TOOLTIP_PROPS } from "./chartTheme";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export default function TrendChart({ rounds }) {
  const data = rounds.map((row) => ({ round: row.Round, f1: row["F1-score"] }));

  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" vertical={false} />
        <XAxis
          dataKey="round"
          tick={{ fontSize: 11 }}
          label={{ value: "Federated round", position: "insideBottom", offset: -10, style: { fontSize: 11 } }}
        />
        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
        <Tooltip {...TOOLTIP_PROPS} formatter={(value) => value.toFixed(4)} labelFormatter={(label) => `Round ${label}`} />
        <Line type="monotone" dataKey="f1" stroke="#0F2742" strokeWidth={2} dot={false} name="F1-score" />
      </LineChart>
    </ResponsiveContainer>
  );
}
