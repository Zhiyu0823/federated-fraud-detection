import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP_PROPS } from "./chartTheme";
import { FED_COLOR } from "../evaluationFormat";

// Validation PR-AUC per federated round, mean ± SD over seeds, with the
// round each seed selected marked as a vertical line.
export default function ValidationCurveChart({ scenario }) {
  const data = scenario.rounds.map((r) => ({
    round: r.round,
    mean: r.pr_auc.mean,
    band: [r.pr_auc.mean - r.pr_auc.sd, r.pr_auc.mean + r.pr_auc.sd],
  }));
  const values = data.flatMap((d) => d.band);
  const lo = Math.floor(Math.min(...values) * 50) / 50;
  const hi = Math.ceil(Math.max(...values) * 50) / 50;

  return (
    <div role="img" aria-label={`Validation PR-AUC per round for ${scenario.label}, mean over seeds; selected rounds ${scenario.selected_rounds.map((s) => s.round).join(", ")}`}>
      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={data} margin={{ top: 10, right: 24, left: 10, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#dde3ea" />
          <XAxis dataKey="round" tick={{ fontSize: 11 }} label={{ value: "Federated round", position: "insideBottom", offset: -12, style: { fontSize: 12 } }} />
          <YAxis domain={[lo, hi]} tick={{ fontSize: 11 }} tickFormatter={(v) => v.toFixed(2)}
            label={{ value: "Validation PR-AUC", angle: -90, position: "insideLeft", style: { fontSize: 12 } }} />
          <Tooltip {...TOOLTIP_PROPS} formatter={(value, name) => (Array.isArray(value) ? [`${value[0].toFixed(3)} – ${value[1].toFixed(3)}`, "± 1 SD"] : [Number(value).toFixed(4), name])} labelFormatter={(label) => `Round ${label}`} />
          <Area dataKey="band" stroke="none" fill={FED_COLOR} fillOpacity={0.14} name="± 1 SD" />
          <Line type="monotone" dataKey="mean" stroke={FED_COLOR} strokeWidth={2} dot={false} name="Mean over seeds" />
          {scenario.selected_rounds.map((s) => (
            <ReferenceLine key={s.seed} x={s.round} stroke="#8a5600" strokeDasharray="4 3"
              label={{ value: `seed ${s.seed}`, position: "top", fontSize: 10, fill: "#8a5600" }} />
          ))}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
