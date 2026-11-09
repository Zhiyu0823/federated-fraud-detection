import { useMemo, useState } from "react";

// onRowClick (optional) makes every row a button: click, Enter or Space.
export default function SortableTable({ columns, rows, filterKeys = [], rowClassName, onRowClick, rowLabel, emptyText = "No records." }) {
  const [sortKey, setSortKey] = useState(null);
  const [sortDir, setSortDir] = useState("asc");
  const [filter, setFilter] = useState("");

  const visibleRows = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    let result = rows;

    if (needle && filterKeys.length) {
      result = result.filter((row) =>
        filterKeys.some((key) => String(row[key] ?? "").toLowerCase().includes(needle)),
      );
    }

    if (sortKey) {
      result = [...result].sort((a, b) => {
        const av = a[sortKey];
        const bv = b[sortKey];
        if (av === bv) return 0;
        if (av === null || av === undefined) return 1;
        if (bv === null || bv === undefined) return -1;
        const cmp = av < bv ? -1 : 1;
        return sortDir === "asc" ? cmp : -cmp;
      });
    }

    return result;
  }, [rows, filter, filterKeys, sortKey, sortDir]);

  function toggleSort(key) {
    if (sortKey === key) {
      setSortDir((dir) => (dir === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("asc");
    }
  }

  return (
    <div>
      {filterKeys.length > 0 && (
        <input
          className="filter-input"
          placeholder="Filter rows..."
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
      )}
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column.key} onClick={() => toggleSort(column.key)} title="Click to sort">
                  {column.label}
                  {sortKey === column.key ? (sortDir === "asc" ? " ▲" : " ▼") : ""}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visibleRows.length === 0 && (
              <tr>
                <td colSpan={columns.length} className="muted">
                  {emptyText}
                </td>
              </tr>
            )}
            {visibleRows.map((row, index) => (
              <tr
                key={row.id ?? index}
                className={`${rowClassName ? rowClassName(row) : ""}${onRowClick ? " clickable-row" : ""}`}
                {...(onRowClick && {
                  tabIndex: 0,
                  role: "button",
                  "aria-label": rowLabel ? rowLabel(row) : undefined,
                  onClick: () => onRowClick(row),
                  onKeyDown: (event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      onRowClick(row);
                    }
                  },
                })}
              >
                {columns.map((column) => (
                  <td key={column.key}>
                    {column.render ? column.render(row[column.key], row) : String(row[column.key] ?? "—")}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
