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

export default function ComparisonChart({ models }) {
  const data = models.map((row) => ({
    name: row.Model.replace(" (final)", "").replace(" Logistic Regression", ""),
    "F1-score": row["F1-score"],
    "False Positive Rate": row["False Positive Rate"],
  }));

  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={data} margin={{ top: 10, right: 20, left: 10, bottom: 60 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
        <XAxis dataKey="name" angle={-25} textAnchor="end" interval={0} tick={{ fontSize: 11 }} />
        <YAxis
          label={{ value: "Score", angle: -90, position: "insideLeft", style: { fontSize: 12 } }}
          tick={{ fontSize: 11 }}
        />
        <Tooltip {...TOOLTIP_PROPS} {...TOOLTIP_PROPS} />
        <Legend verticalAlign="top" />
        <Bar dataKey="F1-score" fill="#0F2742" name="F1-score (higher is better)" />
        <Bar dataKey="False Positive Rate" fill="#a86a00" name="False Positive Rate (lower is better)" />
      </BarChart>
    </ResponsiveContainer>
  );
}
