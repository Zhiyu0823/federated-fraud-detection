import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { TOOLTIP_PROPS } from "./chartTheme";

function FraudRateLabel({ x, y, width, index, data }) {
  const row = data[index];
  return (
    <text x={x + width / 2} y={y - 8} textAnchor="middle" fontSize={11} fill="#B42318" fontWeight={600}>
      {row.fraudRate}% fraud
    </text>
  );
}

export default function InstitutionBarChart({ institutions }) {
  const data = Object.entries(institutions).map(([name, stats]) => ({
    name: name.replace("bank_", "Bank ").toUpperCase(),
    Records: stats.records,
    Fraud: stats.fraud_records,
    Legitimate: stats.legitimate_records,
    fraudRate: stats.fraud_percentage,
  }));

  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} margin={{ top: 24, right: 12, left: 0, bottom: 4 }} barCategoryGap="28%">
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" vertical={false} />
        <XAxis dataKey="name" tick={{ fontSize: 11 }} axisLine={false} tickLine={false} />
        <YAxis
          tick={{ fontSize: 10 }}
          tickFormatter={(v) => `${Math.round(v / 1000)}k`}
          axisLine={false}
          tickLine={false}
          width={40}
        />
        <Tooltip {...TOOLTIP_PROPS} formatter={(value, name) => [value.toLocaleString(), name]} />
        <Bar dataKey="Records" fill="#375A7F" radius={[6, 6, 0, 0]} maxBarSize={56}>
          <LabelList content={(props) => <FraudRateLabel {...props} data={data} />} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
