import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP_PROPS } from "./chartTheme";
import { FED_COLOR } from "../evaluationFormat";

// One marker per selected round: runs that chose the same round share it
// ("Runs 42 & 44"), so no label hides another.
function checkpointMarkers(selectedRounds) {
  const byRound = new Map();
  for (const s of selectedRounds) byRound.set(s.round, [...(byRound.get(s.round) ?? []), s.seed]);
  return [...byRound].map(([round, seeds]) => ({
    round,
    label: seeds.length > 1 ? `Runs ${seeds.join(" & ")}` : `Run ${seeds[0]}`,
  }));
}

// Validation PR-AUC per federated round, mean ± SD over runs, with the
// checkpoint each run selected marked as a vertical line.
// `domain` fixes the y-axis (e.g. shared by every scenario); otherwise it fits this scenario.
export default function ValidationCurveChart({ scenario, domain = null }) {
  const data = scenario.rounds.map((r) => ({
    round: r.round,
    mean: r.pr_auc.mean,
    band: [r.pr_auc.mean - r.pr_auc.sd, r.pr_auc.mean + r.pr_auc.sd],
  }));
  const values = data.flatMap((d) => d.band);
  const [lo, hi] = domain ?? [Math.floor(Math.min(...values) * 50) / 50, Math.ceil(Math.max(...values) * 50) / 50];

  return (
    <div role="img" aria-label={`Validation PR-AUC per round for ${scenario.label}, mean over runs; selected checkpoints ${checkpointMarkers(scenario.selected_rounds).map((m) => `round ${m.round} (${m.label})`).join(", ")}`}>
      <ResponsiveContainer width="100%" height={300}>
        {/* Top margin leaves room for the checkpoint labels above the plot. */}
        <ComposedChart data={data} margin={{ top: 26, right: 24, left: 10, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#dde3ea" />
          <XAxis dataKey="round" tick={{ fontSize: 11 }} label={{ value: "Federated round", position: "insideBottom", offset: -12, style: { fontSize: 12 } }} />
          <YAxis domain={[lo, hi]} tick={{ fontSize: 11 }} tickFormatter={(v) => v.toFixed(2)}
            label={{ value: "Validation PR-AUC", angle: -90, position: "insideLeft", style: { fontSize: 12 } }} />
          <Tooltip {...TOOLTIP_PROPS} formatter={(value, name) => (Array.isArray(value) ? [`${value[0].toFixed(3)} – ${value[1].toFixed(3)}`, "± 1 SD"] : [Number(value).toFixed(4), name])} labelFormatter={(label) => `Round ${label}`} />
          <Area dataKey="band" stroke="none" fill={FED_COLOR} fillOpacity={0.14} name="± 1 SD" />
          <Line type="monotone" dataKey="mean" stroke={FED_COLOR} strokeWidth={2} dot={false} name="Mean over runs" />
          {checkpointMarkers(scenario.selected_rounds).map((m) => (
            <ReferenceLine key={m.round} x={m.round} stroke="#8a5600" strokeDasharray="4 3"
              label={{ value: m.label, position: "top", fontSize: 10, fill: "#8a5600" }} />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
