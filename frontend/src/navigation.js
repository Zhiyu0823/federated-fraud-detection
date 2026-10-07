import {
  LayoutDashboard,
  Database,
  Building2,
  Settings2,
  BarChart3,
  Layers,
  Search,
  AlertTriangle,
  Brain,
  ShieldCheck,
  ScrollText,
  Info,
  GitCompare,
} from "lucide-react";

export const NAV_GROUPS = [
  {
    title: null,
    items: [{ path: "/overview", label: "Overview", icon: LayoutDashboard }],
  },
  {
    title: "Data",
    items: [
      { path: "/dataset", label: "Dataset", icon: Database },
      { path: "/institutions", label: "Institutions", icon: Building2 },
    ],
  },
  {
    title: "Models",
    items: [
      { path: "/training", label: "Training", icon: Settings2 },
      { path: "/comparison", label: "Comparison", icon: BarChart3 },
      { path: "/scenarios", label: "Scenarios", icon: GitCompare, hint: "IID vs non-IID" },
      { path: "/versions", label: "Versions", icon: Layers },
    ],
  },
  {
    title: "Analysis",
    items: [
      { path: "/prediction", label: "Predictions", icon: Search },
      { path: "/anomaly", label: "Anomalies", icon: AlertTriangle },
      { path: "/explainability", label: "Explainability", icon: Brain },
    ],
  },
  {
    title: "Governance",
    items: [
      { path: "/privacy", label: "Privacy & Security", icon: ShieldCheck },
      { path: "/audit", label: "Audit Logs", icon: ScrollText },
    ],
  },
];

export const SYSTEM_ITEM = {
  path: "/system",
  label: "System Information",
  icon: Info,
};

export const ALL_ROUTES = [
  ...NAV_GROUPS.flatMap((group) => group.items),
  SYSTEM_ITEM,
];
