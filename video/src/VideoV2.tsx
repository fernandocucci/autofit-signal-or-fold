import React from "react";
import { AbsoluteFill, Audio, Easing, Sequence, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { Chapter, SignalArt, artFor } from "./SignalArt";

const grotesk = '"Helvetica Neue", Arial, sans-serif';
const serif = 'Georgia, "Times New Roman", serif';
const mono = 'Menlo, "Courier New", monospace';

type Scene = { id: string; frames: number; steps: number[]; audio: { file: string; from: number }[] };
type Dec = { name: string; gain: number; lo: number; hi: number; run: boolean };
export type Data = { fps: number; facts: Record<string, number | string>; decisions: Record<string, Dec[]>; scenes: Scene[] };

const C = { paper: "#f4f6fb", ink: "#0b142d", blue: "#214dea", amber: "#bc490c", grey: "#485671", rule: "#cfd6e6" };
const n = (v: number | string) => Number(v).toLocaleString("en-US");
const sg = (v: number | string, d = 5) => (Number(v) < 0 ? "-" : "+") + Math.abs(Number(v)).toFixed(d);
const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;

// A scene is a list of steps. Each step starts when its word is spoken (see build.py).
const Steps = React.createContext<number[]>([]);
const useStep = () => {
  const starts = React.useContext(Steps), f = useCurrentFrame();
  let i = 0;
  while (i + 1 < starts.length && starts[i + 1] <= f) i++;
  return i;
};
const useIn = (at: number, delay = 0, dur = 9) => {
  const starts = React.useContext(Steps);
  return interpolate(useCurrentFrame() - (starts[at] ?? 1e9) - delay, [0, dur], [0, 1], { ...clamp, easing: Easing.out(Easing.poly(4)) });
};

// Full-screen card, on screen for steps from..to. Cuts in hard, with a small settle.
const Card: React.FC<{ from: number; to?: number; bg?: string; fg?: string; style?: React.CSSProperties; children: React.ReactNode }> = ({ from, to = from, bg = C.paper, fg = C.ink, style, children }) => {
  const step = useStep(), p = useIn(from, 0, 12);

  const dark = bg !== C.paper;
  const accent = dark ? (bg===C.blue ? "#acf5fc" : "#7eaeff") : C.blue;
  const chapter = React.useContext(Chapter);
  if (step < from || step > to) return null;
  const chart = (chapter==="signal" && from===2) || (chapter==="noise" && from===1);
  return (
    <AbsoluteFill style={{background: `radial-gradient(ellipse at 86% 44%, ${dark ? (bg===C.blue?"#4769ff":"#192d5a") : "#e2eafe"}, ${bg} 65%)`, color:fg}}>
      <SignalArt start={from} dark={dark} accent={accent}/>
      <AbsoluteFill style={{padding:"140px 110px 95px",justifyContent:"center", ...style,
        ...(artFor(chapter,from) ? {paddingRight:800} : {}),
        ...(chart ? {padding:"133px 110px 44px"} : {}),
        transform:`translateY(${(1-p)*24}px)`}}>{children}</AbsoluteFill>
    </AbsoluteFill>
  );
};
// Element that enters at a step and stays.
const A: React.FC<{ at: number; delay?: number; y?: number; inline?: boolean; style?: React.CSSProperties; children: React.ReactNode }> = ({ at, delay, y = 46, inline, style, children }) => {
  const p = useIn(at, delay);
  return <div style={{ display: inline ? "inline-block" : undefined, opacity: Math.min(1, p * 4), transform: `translateY(${(1 - p) * y}px)`, ...style }}>{children}</div>;
};
const T: React.FC<{ size?: number; style?: React.CSSProperties; children: React.ReactNode }> = ({ size = 128, style, children }) => (
  <div style={{ fontFamily: grotesk, fontWeight: 700, fontSize: size, lineHeight: 1.06, letterSpacing: "-0.045em", ...style }}>{children}</div>
);
const I: React.FC<{ color?: string; children: React.ReactNode }> = ({ color = C.blue, children }) => (
  <span style={{ fontFamily: serif, fontStyle: "italic", fontWeight: 400, letterSpacing: "-0.02em", color, fontSize: "1em" }}>{children}</span>
);
const Num: React.FC<{ size?: number; color?: string; style?: React.CSSProperties; children: React.ReactNode }> = ({ size = 300, color, style, children }) => (
  <div style={{ fontFamily: grotesk, fontWeight: 700, fontSize: size, lineHeight: 0.9, letterSpacing: "-0.06em", fontVariantNumeric: "tabular-nums", color, ...style }}>{children}</div>
);
const Small: React.FC<{ color?: string; style?: React.CSSProperties; children: React.ReactNode }> = ({ color = C.grey, style, children }) => (
  <div style={{ fontFamily: mono, fontSize: 31, lineHeight: 1.28, letterSpacing: "-0.025em", color, ...style }}>{children}</div>
);


const Row: React.FC<{ at: number; n: string; children: React.ReactNode }> = ({ at, n, children }) => (
  <A at={at} style={{ display: "flex", alignItems: "baseline", gap: 40, borderTop: `2px solid ${C.rule}`, padding: "26px 0 30px" }}>
    <Small color={C.blue} style={{ width: 70 }}>{n}</Small><T size={76}>{children}</T>
  </A>
);

// One row for each column set: the XGBoost gain with its interval against a zero line, then the answer of the gate.
// Rows enter at step `at`. The RUN answers show at step `run`, the FOLD answers at step `fold`.
const Decisions: React.FC<{ rows: Dec[]; at: number; run: number; fold: number; log?: boolean }> = ({ rows, at, run, fold, log }) => {
  const starts = React.useContext(Steps), f = useCurrentFrame();
  const p = (step: number, delay: number) => interpolate(f - (starts[step] ?? 1e9) - delay, [0, 10], [0, 1], { ...clamp, easing: Easing.out(Easing.cubic) });
  const s = (v: number) => (log ? Math.sign(v) * Math.log10(1 + Math.abs(v) / 0.003) : v);
  const lo = Math.min(...rows.map((r) => s(r.lo))), hi = Math.max(...rows.map((r) => s(r.hi)));
  const x = (v: number) => 4 + ((s(v) - lo) / (hi - lo)) * 92;
  const h = Math.min(74, 622 / rows.length);
  return (
    <div style={{ position: "relative", marginTop: 27 }}>
      {rows.map((r, i) => {
        const enter = p(at, i * 2), told = p(r.run ? run : fold, i * 2), color = told > 0 ? (r.run ? C.blue : C.amber) : C.grey;
        return (
          <div key={i} style={{ display: "flex", alignItems: "center", height: h, opacity: enter, borderBottom: "1px solid "+C.rule }}>
            <div style={{ width: 510, fontFamily: mono, fontSize: 31, whiteSpace: "nowrap", overflow: "hidden" }}>{r.name}</div>
            <div style={{ position: "relative", flex: 1, height: "100%" }}>
              <div style={{ position: "absolute", left: `${x(0)}%`, top: 0, bottom: 0, width: 4, marginLeft: -2, background: C.ink }} />
              <div style={{ position: "absolute", left: `${x(r.lo)}%`, width: `${(x(r.hi) - x(r.lo)) * enter}%`, top: h / 2 - 5, height: 10, borderRadius: 5, background: color }} />
              <div style={{ position: "absolute", left: `${x(r.gain)}%`, top: h / 2 - 13, width: 26, height: 26, marginLeft: -13, borderRadius: 13, background: color, border: `4px solid ${C.paper}`, boxSizing: "border-box" }} />
            </div>
            <div style={{ width: 152, textAlign: "center", marginLeft:28, background:color+"16", borderRadius:8, padding:"4px 0", fontFamily: grotesk, fontWeight: 700, fontSize: 34, letterSpacing: "-0.03em", color, opacity: told }}>{r.run ? "RUN" : "FOLD"}</div>
          </div>
        );
      })}
    </div>
  );
};

const Hook: React.FC<{ d: Data }> = ({ d }) => (
  <>
    <Card from={0} to={1}>
      <T size={106}>Autofit writes<br />experiments<br />for <I>TabPFN-4.</I></T>
      <A at={1}><T size={83} style={{ marginTop: 40 }}>Each one costs tokens.</T><Small style={{ marginTop: 24 }}>12,000 to 15,000 tokens for one experiment on my tables</Small></A>
    </Card>
    <Card from={2}>
      <Small>My first table · Autofit tried</Small>
      <div style={{ display: "flex", alignItems: "baseline", gap: 50, marginTop: 20 }}><Num size={355}>{d.facts.n_noise}</Num><T size={102}>sets of<br />new columns</T></div>
    </Card>
    <Card from={3} bg={C.ink} fg={C.paper}><T size={134}>On new rows,<br /><I color={C.paper}>none</I> helped.</T></Card>
    <Card from={4}><T size={145}>Before I pay<br />for an idea,</T></Card>
    <Card from={5} bg={C.blue} fg="#fff"><T size={115}>I want a second<br /><I color="#fff">opinion.</I></T></Card>
  </>
);

const Gate: React.FC = () => {
  const bar = (left: number, width: number, color: string) => (
    <div style={{ position: "relative", height: 60, width: 520, marginTop: 30 }}>
      <div style={{ position: "absolute", left: 200, top: 0, bottom: 0, width: 4, background: "currentColor" }} />
      <div style={{ position: "absolute", left, width, top: 25, height: 10, borderRadius: 5, background: color }} />
      <div style={{ position: "absolute", left: left + width / 2 - 13, top: 17, width: 26, height: 26, borderRadius: 13, background: color }} />
    </div>
  );
  return (
    <>
      <Card from={0} bg={C.ink} fg={C.paper}><T size={190}>This is<br />the <I color={C.paper}>gate.</I></T></Card>
      <Card from={1} to={3} style={{ justifyContent: "flex-start", paddingTop: 200 }}>
        <Small style={{ marginBottom: 30 }}>autofit start --approval · python autofit_gate.py -s session</Small>
        <Row at={1} n="01">Autofit writes an experiment, and waits.</Row>
        <Row at={2} n="02">XGBoost tests it on my laptop,</Row>
        <Row at={3} n="03">on rows that the fold does not use.</Row>
      </Card>
      <Card from={4} to={7}>
        <div style={{ display: "flex", gap: 80 }}>
          <div style={{ flex: 1 }}>
            <T size={64}>Gain clearly above zero</T>
            {bar(260, 200, C.blue)}
            <A at={5}><T size={196} style={{ color: C.blue, marginTop: 30 }}>Run it.</T><Small style={{ marginTop: 14 }}>autofit approve</Small></A>
          </div>
          <A at={6} style={{ flex: 1 }}>
            <T size={76}>If not</T>
            {bar(110, 200, C.amber)}
            <A at={7}><T size={196} style={{ color: C.amber, marginTop: 30 }}><I color={C.amber}>Fold.</I></T><Small style={{ marginTop: 14 }}>autofit skip, with the reason</Small></A>
          </A>
        </div>
      </Card>
      <Card from={8} to={10}>
        <div style={{ display: "flex", gap: 70 }}>
          <div style={{ flex: 1.6 }}><Num size={190} style={{ whiteSpace: "nowrap" }}>10–25 s</Num><Small style={{ marginTop: 20 }}>for one decision</Small></div>
          <A at={9} style={{ flex: 1 }}><Num size={190} color={C.blue}>0</Num><Small style={{ marginTop: 20 }}>TabPFN tokens</Small></A>
          <A at={10} style={{ flex: 1 }}><Num size={190} color={C.blue}>0</Num><Small style={{ marginTop: 20 }}>changes in Autofit</Small></A>
        </div>
      </Card>
    </>
  );
};

const Noise: React.FC<{ d: Data }> = ({ d }) => {
  const step = useStep();
  return (
  <>
    <Card from={0}><Small>Case 1</Small><T size={134} style={{ marginTop: 20 }}>Employee<br /><I>attrition.</I></T></Card>
    <Card from={1} to={3} style={{ padding: "100px 120px 60px" }}>
      <Small>XGBoost gain of each column set · point and 95% interval · black line = zero</Small>
      <T size={77} style={{ marginTop: 26, height: 90 }}>
        {step < 2 ? <>{d.facts.n_noise} column sets, two sessions</> : step < 3 ? <>No interval is <I>above zero.</I></> : <>The gate skips <I color={C.amber}>all {d.facts.n_noise}.</I></>}
      </T>
      <Decisions rows={d.decisions.noise ?? []} at={1} run={3} fold={3} />
    </Card>
    <Card from={4} to={5}>
      <Small>TabPFN-4 · 100,000 new rows · what you keep with the gate, minus what Autofit kept</Small>
      <Num size={190} style={{ marginTop: 30 }}>{sg(d.facts.noise_diff)}</Num>
      <Small style={{ marginTop: 20 }}>ROC AUC · interval {sg(d.facts.noise_lo)} to {sg(d.facts.noise_hi)}</Small>
      <A at={5}><T size={138} style={{ marginTop: 50 }}>Nothing was <I>lost.</I></T></A>
    </Card>
  </>
  );
};

const Signal: React.FC<{ d: Data }> = ({ d }) => {
  const step = useStep();
  return (
  <>
    <Card from={0} to={1}>
      <Small>Case 2</Small><T size={135} style={{ marginTop: 20 }}>Flight <I>delays.</I></T>
      <A at={1}><T size={82} style={{ marginTop: 50 }}>Here the ideas are real.</T><Small style={{ marginTop: 20 }}>Autofit fold score: 0.6144 to 0.7978</Small></A>
    </Card>
    <Card from={2} to={3} style={{ padding: "100px 120px 60px" }}>
      <Small>XGBoost gain against the experiment it builds on · log scale · black line = zero</Small>
      <T size={77} style={{ marginTop: 26, height: 90 }}>
        {step < 3 ? <>The gate approves <I>{d.facts.n_signal} column sets,</I></> : <>and skips <I color={C.amber}>the rest.</I></>}
      </T>
      <Decisions rows={d.decisions.signal ?? []} at={2} run={2} fold={3} log />
    </Card>
    <Card from={4} to={5}>
      <Small>TabPFN-4 · ROC AUC on 30,000 new flights</Small>
      <div style={{ display: "flex", gap: 90, marginTop: 40 }}>
        <div><Num size={196} color={C.blue}>{Number(d.facts.flights_gated).toFixed(4)}</Num><Small color={C.blue} style={{ marginTop: 16 }}>with the gate · {d.facts.flights_run} of {d.facts.flights_total} experiments run</Small></div>
        <div><Num size={196}>{Number(d.facts.flights_autofit).toFixed(4)}</Num><Small style={{ marginTop: 16 }}>Autofit alone · {d.facts.flights_total} of {d.facts.flights_total} experiments run</Small></div>
      </div>
      <A at={5}><T size={112} style={{ marginTop: 60 }}>Fewer runs. <I>No score lost.</I></T><Small style={{ marginTop: 16 }}>difference {sg(d.facts.flights_diff)} · interval {sg(d.facts.flights_lo)} to {sg(d.facts.flights_hi)}</Small></A>
    </Card>
  </>
  );
};

const Tokens: React.FC<{ d: Data }> = ({ d }) => (
  <>
    <Card from={0}><T size={129}>Three finished<br /><I>sessions.</I></T></Card>
    <Card from={1} to={3}>
      <div style={{ display: "flex", gap: 90 }}>
        <div><Num size={205} style={{ whiteSpace: "nowrap" }}>{d.facts.skipped} of {d.facts.total}</Num><Small style={{ marginTop: 18 }}>experiments skipped</Small></div>
        <A at={2}><Num size={205} color={C.blue}>{d.facts.pct}%</Num><Small color={C.blue} style={{ marginTop: 18 }}>of the tokens · {n(d.facts.tokens_skipped)} of {n(d.facts.tokens_all)} quoted</Small></A>
      </div>
      <A at={3}><T size={112} style={{ marginTop: 70 }}>The same score at <I>the end.</I></T></A>
    </Card>
  </>
);

const Live: React.FC<{ d: Data }> = ({ d }) => {
  const a = useIn(3, 0, 20), b = useIn(4, 0, 20), w = (100 * Number(d.facts.live_tokens)) / Number(d.facts.nogate_tokens);
  return (
    <>
      <Card from={0} to={1}>
        <Small>A live session · the gate is the only reviewer</Small>
        <T size={144} style={{ marginTop: 24 }}>No person<br />in the <I>loop.</I></T>
        <A at={1}><T size={70} style={{ marginTop: 50, maxWidth:950 }}>{d.facts.live_written} experiments written. <span style={{ color: C.amber }}>{d.facts.live_skipped} skipped.</span></T></A>
      </Card>
      <Card from={2} to={4}>
        <T size={120}>Same score on <I>new flights.</I></T>
        <Small style={{ marginTop: 16 }}>TabPFN-4 · {Number(d.facts.live_auc).toFixed(4)} with the gate · {Number(d.facts.nogate_auc).toFixed(4)} without</Small>
        <A at={3} style={{ marginTop: 60 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 36 }}><div style={{ height: 100, width: `${0.6 * w * a}%`, background: C.blue, borderRadius: 14 }} /><Num size={110} color={C.blue}>{n(d.facts.live_tokens)}</Num></div>
          <Small color={C.blue} style={{ marginTop: 12 }}>tokens with the gate · budget of {d.facts.live_runs} runs</Small>
        </A>
        <A at={4} style={{ marginTop: 40 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 36 }}><div style={{ height: 100, width: `${60 * b}%`, background: C.grey, borderRadius: 14 }} /><Num size={110} color={C.grey}>{n(d.facts.nogate_tokens)}</Num></div>
          <Small style={{ marginTop: 12 }}>tokens without the gate · {d.facts.nogate_runs} runs</Small>
        </A>
      </Card>
    </>
  );
};

const Mistake: React.FC<{ d: Data }> = ({ d }) => (
  <>
    <Card from={0} bg={C.ink} fg={C.paper}><T size={143}>One <I color="#ffae65">mistake.</I></T></Card>
    <Card from={1}>
      <T size={85}>It skipped an idea that<br />TabPFN-4 <I>liked.</I></T>
      <Small style={{ marginTop: 30 }}>{sg(d.facts.wrong_skip, 4)} ROC AUC on new flights, above what the session kept</Small>
    </Card>
    <Card from={2} to={3}>
      <Small>The cause</Small>
      <T size={112} style={{ marginTop: 24 }}>XGBoost stopped after <I color={C.amber}>9 trees.</I></T>
      <A at={3}><T size={110} style={{ marginTop: 60 }}>Corrected. Both versions<br />are in the repository.</T></A>
    </Card>
  </>
);

const Close: React.FC = () => (
  <>
    <Card from={0} to={1} bg={C.ink} fg={C.paper}>
      <T size={235} style={{ color: "#83acff" }}>Signal,</T>
      <A at={1}><T size={235}>or <I color="#ffae65">fold.</I></T></A>
    </Card>
    <Card from={2} bg={C.blue} fg="#fff">
      <T size={120}>Ask the cheap<br />model <I color="#fff">first.</I></T>
      <Small color="#fff" style={{ marginTop: 50, textTransform: "none" }}>github.com/fernandocucci/autofit-signal-or-fold</Small>
    </Card>
  </>
);

const SCENES: Record<string, React.FC<{ d: Data }>> = { hook: Hook, gate: Gate, noise: Noise, signal: Signal, tokens: Tokens, live: Live, mistake: Mistake, close: Close };

export const Main: React.FC<Data> = (d) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  let at = 0;
  return (
    <AbsoluteFill style={{ background: C.paper, color: C.ink, fontFamily: grotesk }}>
      {d.scenes.map((s) => {
        const from = at, Body = SCENES[s.id];
        at += s.frames;
        return (
          <Sequence key={s.id} name={s.id} from={from} durationInFrames={s.frames}>
            <Chapter.Provider value={s.id}><Steps.Provider value={s.steps}><Body d={d} /></Steps.Provider></Chapter.Provider>
            {s.audio.map((x) => <Sequence key={x.file} from={x.from}><Audio src={staticFile(x.file)} /></Sequence>)}
          </Sequence>
        );
      })}
      <Audio src={staticFile("music.mp3")} loop volume={(f) => 0.55 * interpolate(f, [0, 20, durationInFrames - 45, durationInFrames - 1], [0, 1, 1, 0], clamp)} />
      {/* White with "difference" blending stays readable on paper, blue and black cards. */}
      <AbsoluteFill style={{ mixBlendMode: "difference", color: "#fff", pointerEvents: "none" }}>
        <div style={{ position: "absolute", bottom: 0, left: 0, height: 6, width: `${(frame / durationInFrames) * 100}%`, background: "#fff" }} />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
