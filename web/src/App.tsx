import { useEffect, useRef, useState } from "react";

const API = import.meta.env.VITE_API ?? "http://localhost:8080";

type Zone = { people: number; avg_dwell_s: number; max_dwell_s: number };
type Cam = {
  camera: string; title: string; fps: number; people: number; vehicles: number; in: number; out: number;
  zones: Record<string, Zone>; latency_ms: number; model_ms: number; frames: number; tracks_total: number;
};
type Alert = { time: number; camera: string; kind: string; zone: string; detail: string };

function Spark({ values }: { values: number[] }) {
  const w = 220, h = 40, max = Math.max(1, ...values);
  const pts = values.map((v, i) => `${(i / Math.max(1, values.length - 1)) * w},${h - (v / max) * (h - 4) - 2}`).join(" ");
  return (
    <svg width={w} height={h} aria-label="people over the last 2 minutes">
      <polyline points={pts} fill="none" stroke="#0072B2" strokeWidth={2} />
    </svg>
  );
}

export default function App() {
  const [cams, setCams] = useState<Cam[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [live, setLive] = useState(false);
  const history = useRef<Record<string, number[]>>({});

  useEffect(() => {
    let ws: WebSocket;
    let retry: number;
    const connect = () => {
      ws = new WebSocket(API.replace("http", "ws") + "/ws");
      ws.onopen = () => setLive(true);
      ws.onclose = () => { setLive(false); retry = window.setTimeout(connect, 2000); };
      ws.onmessage = (e) => {
        const d = JSON.parse(e.data) as { cameras: Cam[]; alerts: Alert[] };
        for (const c of d.cameras) {
          const h = (history.current[c.camera] ??= []);
          h.push(c.people);
          if (h.length > 120) h.shift();
        }
        setCams(d.cameras);
        setAlerts(d.alerts);
      };
    };
    connect();
    return () => { window.clearTimeout(retry); ws?.close(); };
  }, []);

  return (
    <div className="page">
      <header>
        <b>Video analytics</b>
        <span className={live ? "dot on" : "dot"} />
        <span className="muted">{live ? "live" : "reconnecting"}</span>
        <span className="tag">Showcase: public MOT16 sequences as camera streams</span>
      </header>
      <main>
        <div className="cams">
          {cams.map((c) => (
            <section key={c.camera} className="card">
              <div className="card-head">
                <b>{c.title}</b>
                <span className="muted">{c.camera}</span>
                <span className="muted right">{c.fps} fps, model {c.model_ms} ms</span>
              </div>
              <img src={`${API}/stream/${c.camera}.mjpg`} alt={`annotated stream ${c.camera}`} />
              <div className="stats">
                <div><span>People now</span><b>{c.people}</b></div>
                <div><span>Vehicles now</span><b>{c.vehicles}</b></div>
                <div><span>Line in / out</span><b>{c.in} / {c.out}</b></div>
                <div><span>Tracks seen</span><b>{c.tracks_total}</b></div>
                <div className="spark"><span>People, last 2 min</span><Spark values={history.current[c.camera] ?? []} /></div>
              </div>
              <table>
                <thead><tr><th>Zone</th><th className="r">People</th><th className="r">Avg dwell</th><th className="r">Max dwell</th></tr></thead>
                <tbody>
                  {Object.entries(c.zones).map(([name, z]) => (
                    <tr key={name}><td>{name}</td><td className="r">{z.people}</td><td className="r">{z.avg_dwell_s} s</td><td className="r">{z.max_dwell_s} s</td></tr>
                  ))}
                </tbody>
              </table>
            </section>
          ))}
        </div>
        <aside className="card alerts">
          <div className="card-head"><b>Alerts</b><span className="muted">dwell over limit, zone over capacity</span></div>
          {alerts.length === 0 && <p className="muted pad">None yet</p>}
          {alerts.map((a, i) => (
            <div key={i} className={`alert ${a.kind}`}>
              <div><b>{a.kind === "dwell" ? "Long dwell" : "Over capacity"}</b> <span className="muted">{a.camera} / {a.zone}</span></div>
              <div className="muted">{a.detail}, {new Date(a.time * 1000).toLocaleTimeString()}</div>
            </div>
          ))}
        </aside>
      </main>
    </div>
  );
}
