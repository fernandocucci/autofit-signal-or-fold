import { Main as V2 } from "./VideoV2";
import { Composition } from "remotion";
import { Main, type Data } from "./Video";

const empty: Data = { fps: 30, facts: {}, decisions: {}, scenes: [] };

export const RemotionRoot: React.FC = () => (
  <>
  <Composition
    id="Main"
    component={Main}
    durationInFrames={1}
    fps={30}
    width={1920}
    height={1080}
    defaultProps={empty}
    calculateMetadata={({ props }) => ({
      durationInFrames: Math.max(1, props.scenes.reduce((n, s) => n + s.frames, 0)),
    })}
  />
  <Composition
    id="SignalV2"
    component={V2}
    durationInFrames={1}
    fps={30}
    width={1920}
    height={1080}
    defaultProps={empty}
    calculateMetadata={({ props }) => ({
      durationInFrames: Math.max(1, props.scenes.reduce((n, s) => n + s.frames, 0)),
    })}
  />
  </>
);
