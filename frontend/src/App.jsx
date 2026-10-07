import { BrowserRouter, Navigate, NavLink, Route, Routes } from "react-router-dom";
import { NAV_GROUPS, SYSTEM_ITEM, ALL_ROUTES } from "./navigation";
import Overview from "./pages/Overview";
import Dataset from "./pages/Dataset";
import Institutions from "./pages/Institutions";
import Training from "./pages/Training";
import ModelVersions from "./pages/ModelVersions";
import Scenarios from "./pages/Scenarios";
import ModelComparison from "./pages/ModelComparison";
import Prediction from "./pages/Prediction";
import AnomalyDetection from "./pages/AnomalyDetection";
import Explainability from "./pages/Explainability";
import PrivacySecurity from "./pages/PrivacySecurity";
import AuditLogs from "./pages/AuditLogs";
import SystemInfo from "./pages/SystemInfo";

const PAGES = {
  "/overview": <Overview />,
  "/dataset": <Dataset />,
  "/institutions": <Institutions />,
  "/training": <Training />,
  "/versions": <ModelVersions />,
  "/scenarios": <Scenarios />,
  "/comparison": <ModelComparison />,
  "/prediction": <Prediction />,
  "/anomaly": <AnomalyDetection />,
  "/explainability": <Explainability />,
  "/privacy": <PrivacySecurity />,
  "/audit": <AuditLogs />,
  "/system": <SystemInfo />,
};

function SidebarLink({ item }) {
  const Icon = item.icon;
  return (
    <NavLink
      to={item.path}
      title={item.hint}
      className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
    >
      <Icon size={18} strokeWidth={1.75} aria-hidden="true" />
      <span>{item.label}</span>
    </NavLink>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <div className="app">
        <aside className="sidebar">
          <div className="brand">
            <div className="brand-title">Fraud Analytics</div>
            <div className="brand-subtitle">Federated Intelligence</div>
          </div>

          <nav className="nav">
            {NAV_GROUPS.map((group, index) => (
              <div className="nav-group" key={group.title ?? `top-${index}`}>
                {group.title && <div className="nav-group-title">{group.title}</div>}
                {group.items.map((item) => (
                  <SidebarLink key={item.path} item={item} />
                ))}
              </div>
            ))}
          </nav>

          <div className="sidebar-footer">
            <SidebarLink item={SYSTEM_ITEM} />
          </div>
        </aside>

        <main className="main">
          <Routes>
            <Route path="/" element={<Navigate to="/overview" replace />} />
            {ALL_ROUTES.map((item) => (
              <Route key={item.path} path={item.path} element={PAGES[item.path]} />
            ))}
          </Routes>
        </main>
      </div>
    </BrowserRouter>
  );
}
