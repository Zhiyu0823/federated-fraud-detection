import { TOOLTIP_PROPS } from "./chartTheme";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function CoefficientChart({ features }) {
  const top = features.slice(0, 12);

  return (
    <ResponsiveContainer width="100%" height={360}>
      <BarChart data={top} layout="vertical" margin={{ top: 10, right: 30, left: 30, bottom: 20 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
        <XAxis
          type="number"
          tick={{ fontSize: 11 }}
          label={{ value: "Coefficient (positive raises fraud risk)", position: "insideBottom", offset: -10, style: { fontSize: 12 } }}
        />
        <YAxis type="category" dataKey="feature" width={60} tick={{ fontSize: 11 }} />
        <Tooltip {...TOOLTIP_PROPS} {...TOOLTIP_PROPS} />
        <Bar dataKey="coefficient" name="Coefficient">
          {top.map((row) => (
            <Cell key={row.feature} fill={row.coefficient >= 0 ? "#b42318" : "#2F8F83"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
