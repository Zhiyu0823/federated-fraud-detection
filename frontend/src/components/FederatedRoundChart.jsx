import { TOOLTIP_PROPS } from "./chartTheme";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function FederatedRoundChart({ rounds }) {
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart data={rounds} margin={{ top: 10, right: 24, left: 10, bottom: 24 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
        <XAxis
          dataKey="Round"
          tick={{ fontSize: 11 }}
          label={{ value: "Federated round", position: "insideBottom", offset: -12, style: { fontSize: 12 } }}
        />
        <YAxis
          domain={[0, 1]}
          tick={{ fontSize: 11 }}
          label={{ value: "Score (0 to 1)", angle: -90, position: "insideLeft", style: { fontSize: 12 } }}
        />
        <Tooltip {...TOOLTIP_PROPS} {...TOOLTIP_PROPS} />
        <Legend verticalAlign="top" />
        <Line type="monotone" dataKey="F1-score" stroke="#0F2742" strokeWidth={2} dot={false} name="F1-score" />
        <Line type="monotone" dataKey="Recall" stroke="#2F8F83" strokeWidth={1.5} dot={false} name="Recall" />
        <Line type="monotone" dataKey="Precision" stroke="#375A7F" strokeWidth={1.5} dot={false} name="Precision" />
      </LineChart>
    </ResponsiveContainer>
  );
}
