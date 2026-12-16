import { Link } from "@tanstack/react-router";

const RULE = ["█".repeat(40), "▓".repeat(40), "▒".repeat(40), "░".repeat(40)];

export function Mast({ page }: { page: "tracker" | "ask" }) {
  return (
    <header className="sw-head">
      <div className="sw-rule" aria-hidden="true">
        {RULE.map((row) => (
          <span key={row[0]}>{row}</span>
        ))}
      </div>
      <div className="sw-band">
        <pre className="sw-ansi" role="img" aria-label="Sherwood">
          <span className="l1">{"   _____ __                                       __"}</span>
          {"\n"}
          <span className="l2">{"  / ___// /_  ___  ______      ______  ____  ____/ /"}</span>
          {"\n"}
          <span className="l3">{"  \\__ \\/ __ \\/ _ \\/ ___/ | /| / / __ \\/ __ \\/ __  /"}</span>
          {"\n"}
          <span className="l4">{" ___/ / / / /  __/ /   | |/ |/ / /_/ / /_/ / /_/ /"}</span>
          {"\n"}
          <span className="l5">{"/____/_/ /_/\\___/_/    |__/|__/\\____/\\____/\\__,_/"}</span>
        </pre>
        <div className="sw-title">
          <div className="sw-name">
            <h1 className="sw-mark">SHERWOOD</h1>
            <span className="sw-tag">{page === "ask" ? "ask" : "tracker"}</span>
          </div>
          <div className="sw-chain">
            <span className="sw-dot" />
            Robinhood Chain · 4663
          </div>
        </div>
      </div>
      <div className="sw-rule sw-back" aria-hidden="true">
        {RULE.map((row) => (
          <span key={`b${row[0]}`}>{row}</span>
        ))}
      </div>
      <nav className="sw-nav">
        <Link to="/" activeOptions={{ exact: true }} activeProps={{ className: "on" }}>
          Tracker
        </Link>
        <Link to="/ask" search={{ pack: "" }} activeProps={{ className: "on" }}>
          Ask
        </Link>
      </nav>
    </header>
  );
}

export function Foot() {
  return (
    <footer className="sw-foot">
      <p>The model runs on this device. A question is not uploaded.</p>
      <p className="sw-disc">
        Not affiliated with Robinhood Markets. Not financial advice. Robinhood Markets, Inc. ile ilişkili değildir.
        Yatırım tavsiyesi değildir.
      </p>
      <div className="sw-hr">
        <span>
          --[ <b>EOF</b> ]
        </span>
        <span className="dash">{"-".repeat(160)}</span>
      </div>
    </footer>
  );
}
