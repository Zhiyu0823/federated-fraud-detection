import { BANKS, bankName } from "../evaluationFormat";

// The institution whose transactions are scored; with the local Isolation
// Forest deployed, that bank's own model scores them.
export default function BankSelector({ value, onChange, label = "Score as institution" }) {
  return (
    <div className="bank-selector">
      <span className="bank-selector-label">{label}</span>
      <div className="chip-row inline" role="group" aria-label={label}>
        {BANKS.map((bank) => (
          <button
            key={bank}
            type="button"
            className={`chip${value === bank ? " active" : ""}`}
            aria-pressed={value === bank}
            onClick={() => onChange(bank)}
          >
            {bankName(bank)}
          </button>
        ))}
      </div>
    </div>
  );
}
