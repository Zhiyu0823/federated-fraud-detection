import { useMemo } from "react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const DEFAULT_BIN_WIDTH = 0.01;
const DEFAULT_TICK_STEP = 0.05;
const NORMAL_COLOR = "#375A7F";
const FRAUD_COLOR = "#B42318";
const THRESHOLD_COLOR = "#B54708";

// Avoids floating-point drift such as 0.15000000000000002 in bin edges.
const round = (value) => Math.round(value * 10000) / 10000;

// Rounded, fixed-width bins. Each bin stores raw counts and each class's
// share (% of that class), so the very rare fraud class can be compared
// with the normal class by shape rather than by raw count.
function buildBins(scores, labels, BIN_WIDTH, TICK_STEP) {
  const min = scores.reduce((lo, s) => (s < lo ? s : lo), Infinity);
  const max = scores.reduce((hi, s) => (s > hi ? s : hi), -Infinity);
  const start = round(Math.floor(min / BIN_WIDTH) * BIN_WIDTH);
  const end = round(Math.ceil(max / BIN_WIDTH) * BIN_WIDTH);
  const count = Math.max(Math.round((end - start) / BIN_WIDTH), 1);

  const bins = Array.from({ length: count }, (_, i) => ({
    x: round(start + i * BIN_WIDTH),
    end: round(start + (i + 1) * BIN_WIDTH),
    normal: 0,
    fraud: 0,
  }));

  let totalNormal = 0;
  let totalFraud = 0;
  scores.forEach((score, i) => {
    const index = Math.min(Math.floor((score - start) / BIN_WIDTH), count - 1);
    if (labels[i] === 1) {
      bins[index].fraud += 1;
      totalFraud += 1;
    } else {
      bins[index].normal += 1;
      totalNormal += 1;
    }
  });

  bins.forEach((bin) => {
    bin.normalShare = totalNormal ? (bin.normal / totalNormal) * 100 : 0;
    bin.fraudShare = totalFraud ? (bin.fraud / totalFraud) * 100 : 0;
  });

  // Step areas draw each value from its x to the next point, so a closing
  // point is needed for the last bin to have a width.
  const last = bins[bins.length - 1];
  bins.push({ ...last, x: last.end, closing: true });

  const ticks = [];
  for (let t = Math.ceil(start / TICK_STEP) * TICK_STEP; t <= end + 1e-9; t += TICK_STEP) {
    ticks.push(round(t));
  }

  return { bins, start, end, ticks };
}

function HistogramTooltip({ active, payload, formatTick }) {
  if (!active || !payload?.length) return null;
  const bin = payload[0].payload;
  if (bin.closing) return null;
  const total = bin.normal + bin.fraud;
  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">
        Score {formatTick(bin.x)} to {formatTick(bin.end)}
      </div>
      <div>
        Legitimate: <strong>{bin.normal.toLocaleString()}</strong> ({bin.normalShare.toFixed(2)}% of legitimate)
      </div>
      <div>
        Known fraud: <strong>{bin.fraud.toLocaleString()}</strong> ({bin.fraudShare.toFixed(2)}% of fraud)
      </div>
      <div>
        Fraud proportion in this range:{" "}
        <strong>{total ? ((bin.fraud / total) * 100).toFixed(2) : "0.00"}%</strong>
      </div>
    </div>
  );
}

const fixed2 = (t) => t.toFixed(2);

// scale: "share" plots each class as a % of its own total (shapes are
// comparable despite the imbalance); "count" plots raw transaction counts.
// scores and threshold are on the axis scale (e.g. log10 of a reconstruction
// error); formatTick turns an axis value back into the label shown.
export default function AnomalyScoreChart({
  scores, labels, threshold, scale = "share", binWidth = DEFAULT_BIN_WIDTH, tickStep = DEFAULT_TICK_STEP,
  formatTick = fixed2, axisLabel = "Anomaly score (higher = more unusual)",
}) {
  const isShare = scale === "share";
  // Rebuilt only when the data changes, not on every threshold slider move.
  const { bins, start, end, ticks } = useMemo(
    () => buildBins(scores, labels, binWidth, tickStep), [scores, labels, binWidth, tickStep]);

  const showThreshold = threshold !== undefined && threshold >= start && threshold <= end;

  return (
    <ResponsiveContainer width="100%" height={300}>
      <ComposedChart data={bins} margin={{ top: 24, right: 24, left: 10, bottom: 30 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#DCE3EC" />
        <XAxis
          type="number"
          dataKey="x"
          domain={[start, end]}
          ticks={ticks}
          tickFormatter={formatTick}
          tick={{ fontSize: 11 }}
          label={{
            value: axisLabel,
            position: "insideBottom",
            offset: -15,
            style: { fontSize: 12 },
          }}
        />
        <YAxis
          tickFormatter={(v) => (isShare ? `${v}%` : v.toLocaleString())}
          tick={{ fontSize: 11 }}
          label={{
            value: isShare ? "% of class" : "Transactions",
            angle: -90,
            position: "insideLeft",
            style: { fontSize: 12 },
          }}
        />
        <Tooltip content={<HistogramTooltip formatTick={formatTick} />} />
        <Legend verticalAlign="top" iconSize={10} wrapperStyle={{ fontSize: 12, top: 0 }} />

        {showThreshold && (
          <ReferenceArea
            x1={threshold}
            x2={end}
            fill={THRESHOLD_COLOR}
            fillOpacity={0.07}
            ifOverflow="hidden"
            label={{ value: "Flagged as anomaly", position: "insideTop", fill: THRESHOLD_COLOR, fontSize: 11 }}
          />
        )}

        <Area
          type="stepAfter"
          dataKey={isShare ? "normalShare" : "normal"}
          name="Legitimate"
          stroke={NORMAL_COLOR}
          fill={NORMAL_COLOR}
          fillOpacity={0.25}
          isAnimationActive={false}
        />
        <Area
          type="stepAfter"
          dataKey={isShare ? "fraudShare" : "fraud"}
          name="Known fraud"
          stroke={FRAUD_COLOR}
          fill={FRAUD_COLOR}
          fillOpacity={0.3}
          isAnimationActive={false}
        />

        {showThreshold && (
          <ReferenceLine
            x={threshold}
            stroke={THRESHOLD_COLOR}
            strokeWidth={2}
            strokeDasharray="5 3"
            label={{
              value: `Anomaly threshold ${formatTick(threshold)}`,
              position: "top",
              fill: THRESHOLD_COLOR,
              fontSize: 11,
            }}
          />
        )}
      </ComposedChart>
    </ResponsiveContainer>
  );
}
