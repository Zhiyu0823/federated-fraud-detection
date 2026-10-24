import { useEffect, useState } from "react";

// Loads several independent sources with Promise.allSettled, so one missing
// result file only breaks the card that needs it. Returns
// { loading, sections: { key: { data, error } } }.
export function useSections(loaders) {
  const [state, setState] = useState({ loading: true, sections: {} });

  useEffect(() => {
    let cancelled = false;
    const keys = Object.keys(loaders);
    Promise.allSettled(keys.map((key) => loaders[key]())).then((results) => {
      if (cancelled) return;
      const sections = {};
      results.forEach((result, i) => {
        sections[keys[i]] =
          result.status === "fulfilled" ? { data: result.value, error: null } : { data: null, error: result.reason };
      });
      setState({ loading: false, sections });
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return state;
}
