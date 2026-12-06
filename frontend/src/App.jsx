import { useEffect, useRef, useState } from "react";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Menu, X } from "lucide-react";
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

function SidebarLink({ item, onSelect }) {
  const Icon = item.icon;
  return (
    <NavLink
      to={item.path}
      title={item.hint}
      onClick={onSelect}
      className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
    >
      <Icon size={18} strokeWidth={1.75} aria-hidden="true" />
      <span className="nav-label">{item.label}</span>
    </NavLink>
  );
}

// The three sidebar layouts (full, icon-only, menu) are set in styles.css;
// this is the width below which the sidebar becomes a menu.
const MENU_QUERY = "(max-width: 899px)";

function Shell() {
  const [menuOpen, setMenuOpen] = useState(false);
  const { pathname } = useLocation();
  const menuButtonRef = useRef(null);
  const closeButtonRef = useRef(null);
  const closeMenu = () => setMenuOpen(false);

  // Choosing a page, or widening the window, closes the menu.
  useEffect(() => {
    setMenuOpen(false);
  }, [pathname]);
  useEffect(() => {
    const query = window.matchMedia(MENU_QUERY);
    const onChange = () => setMenuOpen(false);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  // While open: focus moves into the menu, Escape closes it and the page
  // behind it does not scroll. Focus returns to the menu button on closing.
  useEffect(() => {
    if (!menuOpen) return undefined;
    const button = menuButtonRef.current;
    closeButtonRef.current?.focus();
    document.body.classList.add("menu-open");
    function onKey(event) {
      if (event.key === "Escape") setMenuOpen(false);
    }
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.classList.remove("menu-open");
      button?.focus();
    };
  }, [menuOpen]);

  return (
    <div className="app">
      <header className="topbar" inert={menuOpen}>
        <button
          type="button"
          ref={menuButtonRef}
          className="menu-button"
          aria-label="Open navigation menu"
          aria-expanded={menuOpen}
          aria-controls="sidebar"
          onClick={() => setMenuOpen(true)}
        >
          <Menu size={20} aria-hidden="true" />
        </button>
        <span className="brand-title">Fraud Analytics</span>
      </header>

      {menuOpen && <div className="menu-backdrop" onClick={closeMenu} />}

      <aside id="sidebar" className={`sidebar${menuOpen ? " open" : ""}`}>
        <div className="brand">
          <div className="brand-text">
            <div className="brand-title">Fraud Analytics</div>
            <div className="brand-subtitle">Federated Intelligence</div>
          </div>
          <div className="brand-short" aria-hidden="true">FA</div>
          <button
            type="button"
            ref={closeButtonRef}
            className="menu-button menu-close"
            aria-label="Close navigation menu"
            onClick={closeMenu}
          >
            <X size={18} aria-hidden="true" />
          </button>
        </div>

        <nav className="nav" aria-label="Main">
          {NAV_GROUPS.map((group, index) => (
            <div className="nav-group" key={group.title ?? `top-${index}`}>
              {group.title && <div className="nav-group-title"><span>{group.title}</span></div>}
              {group.items.map((item) => (
                <SidebarLink key={item.path} item={item} onSelect={closeMenu} />
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <SidebarLink item={SYSTEM_ITEM} onSelect={closeMenu} />
        </div>
      </aside>

      <main className="main" inert={menuOpen}>
        <Routes>
          <Route path="/" element={<Navigate to="/overview" replace />} />
          {ALL_ROUTES.map((item) => (
            <Route key={item.path} path={item.path} element={PAGES[item.path]} />
          ))}
        </Routes>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Shell />
    </BrowserRouter>
  );
}
