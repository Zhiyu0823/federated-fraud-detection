import { TOOLTIP_PROPS } from "./chartTheme";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip, Legend } from "recharts";

export default function FraudDonut({ fraud, legitimate }) {
  const data = [
    { name: "Legitimate", value: legitimate },
    { name: "Fraud", value: fraud },
  ];

  return (
    <ResponsiveContainer width="100%" height={220}>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius={55} outerRadius={80} paddingAngle={2}>
          <Cell fill="#375A7F" />
          <Cell fill="#b42318" />
        </Pie>
        <Tooltip {...TOOLTIP_PROPS} formatter={(value) => value.toLocaleString()} />
        <Legend verticalAlign="bottom" />
      </PieChart>
    </ResponsiveContainer>
  );
}
