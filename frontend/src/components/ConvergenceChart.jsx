import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP_PROPS } from "./chartTheme";
import { SCENARIO_STYLE } from "../scenarioStyle";

export default function ConvergenceChart({ rounds }) {
  const modes = Object.keys(SCENARIO_STYLE);
  const byRound = {};
  rounds.forEach((row) => {
    byRound[row.round] = byRound[row.round] || { round: row.round };
    byRound[row.round][row.mode] = row["F1-score"];
  });
  const data = Object.values(byRound).sort((a, b) => a.round - b.round);

  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={data} margin={{ top: 8, right: 16, left: 0, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" vertical={false} />
        <XAxis
          dataKey="round"
          tick={{ fontSize: 11 }}
          label={{ value: "Federated round", position: "insideBottom", offset: -10, style: { fontSize: 11 } }}
        />
        <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "Validation F1 (per-round threshold)", angle: -90, position: "insideLeft", style: { fontSize: 11 } }} />
        <Tooltip {...TOOLTIP_PROPS} formatter={(value) => Number(value).toFixed(4)} labelFormatter={(label) => `Round ${label}`} />
        <Legend verticalAlign="top" />
        {modes.map((mode) => (
          <Line
            key={mode}
            type="monotone"
            dataKey={mode}
            name={SCENARIO_STYLE[mode].label}
            stroke={SCENARIO_STYLE[mode].color}
            strokeWidth={mode === "iid" ? 2.5 : 1.75}
            strokeDasharray={SCENARIO_STYLE[mode].dash}
            dot={false}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
