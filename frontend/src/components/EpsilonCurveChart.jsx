import { CartesianGrid, ComposedChart, ErrorBar, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP_PROPS } from "./chartTheme";
import { FED_COLOR, TARGET_COLOR } from "../evaluationFormat";

// Test F1 against the privacy budget epsilon (log scale), mean ± SD over
// seeds, with the no-DP result as a reference line.
export default function EpsilonCurveChart({ points }) {
  const dp = points
    .filter((p) => p.epsilon !== null)
    .sort((a, b) => a.epsilon - b.epsilon)
    .map((p) => ({ epsilon: p.epsilon, f1: p.f1.mean, sd: p.f1.sd }));
  const reference = points.find((p) => p.epsilon === null);

  return (
    <div role="img" aria-label={`Test F1 by privacy budget: ${dp.map((p) => `epsilon ${p.epsilon} F1 ${p.f1.toFixed(3)}`).join("; ")}${reference ? `; no DP ${reference.f1.mean.toFixed(3)}` : ""}`}>
      <ResponsiveContainer width="100%" height={240}>
        <ComposedChart data={dp} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#dde3ea" />
          <XAxis dataKey="epsilon" type="number" scale="log" domain={["dataMin", "dataMax"]} ticks={dp.map((p) => p.epsilon)}
            tick={{ fontSize: 11 }} label={{ value: "Privacy budget ε (log scale; smaller = more private)", position: "insideBottom", offset: -12, style: { fontSize: 11 } }} />
          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: "Test F1", angle: -90, position: "insideLeft", style: { fontSize: 11 } }} />
          <Tooltip {...TOOLTIP_PROPS} formatter={(v) => Number(v).toFixed(3)} labelFormatter={(e) => `ε = ${e}`} />
          {reference && (
            <ReferenceLine y={reference.f1.mean} stroke="#56677a" strokeDasharray="5 4"
              label={{ value: `No DP ${reference.f1.mean.toFixed(3)}`, position: "insideTopLeft", fontSize: 10, fill: "#56677a" }} />
          )}
          <ReferenceLine y={0.6} stroke={TARGET_COLOR} strokeDasharray="2 3"
            label={{ value: "F1 0.60", position: "insideBottomLeft", fontSize: 10, fill: "#1f6f65" }} />
          <Line dataKey="f1" stroke={FED_COLOR} strokeWidth={2} dot={{ r: 4 }} name="Test F1" isAnimationActive={false}>
            <ErrorBar dataKey="sd" width={4} stroke={FED_COLOR} />
          </Line>
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
