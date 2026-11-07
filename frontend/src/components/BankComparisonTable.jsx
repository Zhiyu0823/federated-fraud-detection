import { VERDICT_TONE, bankName, msPct, num, signed } from "../evaluationFormat";

// Bank-level Local vs Federated rows from /evaluation/noniid (each bank's
// local model and the federated model on that bank's own test population;
// values are means over runs). `detailed` adds the F1 difference and the
// FPR changes at the validation-selected and matched-recall thresholds.
export default function BankComparisonTable({ rows, showScenario = true, detailed = false, caption }) {
  return (
    <div className="table-scroll" role="region" aria-label={caption ?? "Bank-level comparison"} tabIndex={0}>
      <table>
        <thead>
          <tr>
            <th>Bank</th>
            <th>Test frauds</th>
            <th>F1 local → fed</th>
            {detailed && <th>ΔF1</th>}
            <th>FP local → fed</th>
            {detailed && <th>FPR change</th>}
            {detailed && <th>At matched recall</th>}
            <th>Effect</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const o = r.official;
            const fpUp = o.federated_fp.mean > o.local_fp.mean;
            return (
              <tr key={`${r.scenario.key}-${r.bank}`} className={showScenario && r.scenario.role === "baseline" ? "baseline-row" : ""}>
                <th scope="row">
                  {showScenario ? `${r.scenario.label} · ${bankName(r.bank)}` : bankName(r.bank)}
                  {r.profile?.description && <div className="row-note">{r.profile.description}</div>}
                </th>
                <td>{num(o.test_frauds.mean, 0)}</td>
                <td>{num(o.local_f1.mean, 2)} → {num(o.federated_f1.mean, 2)}</td>
                {detailed && <td>{signed(o.delta_f1.mean, 3)}</td>}
                <td className={fpUp ? "text-fail" : ""}>{num(o.local_fp.mean, 1)} → {num(o.federated_fp.mean, 1)}</td>
                {detailed && <td>{msPct(o.fpr_reduction)}</td>}
                {detailed && <td>{msPct(r.matched.fpr_reduction)}</td>}
                <td><span className={`badge ${VERDICT_TONE[o.verdict]}`}>{o.verdict}</span></td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
