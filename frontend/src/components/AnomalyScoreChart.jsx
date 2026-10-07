import { TOOLTIP_PROPS } from "./chartTheme";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const BINS = 30;

function buildHistogram(scores, labels) {
  const min = scores.reduce((lo, s) => (s < lo ? s : lo), Infinity);
  const max = scores.reduce((hi, s) => (s > hi ? s : hi), -Infinity);
  const width = (max - min) / BINS || 1;
  const bins = Array.from({ length: BINS }, (_, i) => ({
    range: (min + i * width).toFixed(2),
    Normal: 0,
    "Known fraud": 0,
  }));
  scores.forEach((score, i) => {
    const index = Math.min(Math.floor((score - min) / width), BINS - 1);
    if (labels[i] === 1) bins[index]["Known fraud"] += 1;
    else bins[index].Normal += 1;
  });
  return bins;
}

export default function AnomalyScoreChart({ scores, labels }) {
  const data = buildHistogram(scores, labels);
  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={data} margin={{ top: 10, right: 20, left: 10, bottom: 30 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
        <XAxis dataKey="range" tick={{ fontSize: 10 }} label={{ value: "Anomaly score (higher = more unusual)", position: "insideBottom", offset: -15, style: { fontSize: 12 } }} />
        <YAxis label={{ value: "Transactions", angle: -90, position: "insideLeft", style: { fontSize: 12 } }} tick={{ fontSize: 11 }} />
        <Tooltip {...TOOLTIP_PROPS} {...TOOLTIP_PROPS} />
        <Legend verticalAlign="top" />
        <Bar dataKey="Normal" stackId="a" fill="#375A7F" />
        <Bar dataKey="Known fraud" stackId="a" fill="#b42318" />
      </BarChart>
    </ResponsiveContainer>
  );
}
