"use client";

import { useEffect, useState, type ReactNode } from "react";

export interface View {
  id: string;
  label: string;
  content: ReactNode;
}

/** One view at a time, switched by click. The URL hash makes each one linkable. */
export default function Views({ title, action, views }: { title: string; action: ReactNode; views: View[] }) {
  const [active, setActive] = useState(views[0].id);

  useEffect(() => {
    const read = () => {
      const id = location.hash.slice(1);
      setActive(views.some((v) => v.id === id) ? id : views[0].id);
      window.scrollTo(0, 0);
    };
    if (location.hash) read();
    addEventListener("hashchange", read);
    return () => removeEventListener("hashchange", read);
  }, [views]);

  return (
    <>
      <header className="top">
        <div className="wrap">
          <h1>{title}</h1>
          <nav aria-label="Views">
            {views.map((v) => (
              <a key={v.id} href={`#${v.id}`} aria-current={v.id === active ? "page" : undefined}>{v.label}</a>
            ))}
          </nav>
          {action}
        </div>
      </header>
      <main className="wrap">
        {views.map((v) => (
          <section key={v.id} id={`view-${v.id}`} aria-label={v.label} hidden={v.id !== active}>
            {v.content}
          </section>
        ))}
      </main>
    </>
  );
}
