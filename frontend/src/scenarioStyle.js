// Shared labels, colours and plain-language definitions for the five
// federated scenarios. Colours follow the project palette; red is kept for
// the label-skew condition because it is the main risk indicator.

export const SCENARIO_STYLE = {
  iid: {
    label: "Federated IID (baseline)",
    color: "#0F2742",
    dash: undefined,
    definition: "Equal-size, equally stratified banks. The controlled baseline used for the main comparison.",
  },
  non_iid_quantity: {
    label: "Quantity skew",
    color: "#375A7F",
    dash: "6 3",
    definition: "Unequal bank sizes: 20%, 50% and 30% of the training data. Fraud rate and Amount are left to chance.",
  },
  non_iid_label: {
    label: "Label skew",
    color: "#B42318",
    dash: "6 3",
    definition: "Equal sizes with different fraud prevalence: about 0.05%, 0.17% and 0.25%.",
  },
  non_iid_feature: {
    label: "Feature skew",
    color: "#2F8F83",
    dash: "6 3",
    definition: "Equal sizes formed by sorting on Amount, so each bank sees a different transaction-value range.",
  },
  non_iid_combined: {
    label: "Combined stress test",
    color: "#A86A00",
    dash: "2 2",
    definition: "Quantity, label and feature skew together. A deliberate stress test, not the only non-IID definition.",
  },
};
