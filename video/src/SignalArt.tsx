import React from "react";
import {useCurrentFrame} from "remotion";

export const Chapter = React.createContext("hook");
const chapters = ["hook","gate","noise","signal","tokens","live","mistake","close"];

// A family of nested orbits. The phase follows the scene, even through cuts.
export const hasArt = (scene:number,start:number) => [[0,2,3,4,5],[0],[0],[0],[0],[0],[0,1],[0,2]][scene]?.includes(start);
export const artFor = (id:string,start:number) => hasArt(chapters.indexOf(id),start);
export const SignalArt: React.FC<{start:number; dark:boolean; accent:string}> = ({start,dark,accent}) => {
  const id = React.useContext(Chapter);
  const scene = chapters.indexOf(id);
  const t = useCurrentFrame()/30;
  const show = hasArt(scene,start);
  const color = dark ? "#f5f8ff" : "#101932";
  const warm = id==="mistake" || id==="noise" || (id==="hook" && start===3);
  const line = warm ? (dark?"#ffae65":"#c55016") : accent;
  return <>
    {show && <svg viewBox="0 0 840 840" style={{position:"absolute",width:760,right:20,top:160}}>
      <defs>
        <linearGradient id="wave" x1="0" x2="1" y1="0" y2="1">
          <stop stopColor={line}/><stop offset=".52" stopColor={line} stopOpacity=".85"/>
          <stop offset="1" stopColor={dark?"#ffffff":"#7295ff"} stopOpacity=".45"/>
        </linearGradient>
      </defs>
      <g transform={`translate(420 420) rotate(${t*5+scene*25})`}>
        <circle r="382" fill="none" stroke={color} opacity=".35" strokeWidth="9" strokeDasharray="1.5 13.5"/>
        {Array.from({length:48},(_,i)=>{
          const u=i/47;
          return <ellipse key={i} cx={45*Math.sin(u*6+t*.67)} cy={0} rx={319-118*u} ry={126+57*Math.sin(t*.6+u*5)}
            transform={`rotate(${u*175+22*Math.sin(5*u+t*.65)})`} fill="none" stroke="url(#wave)" strokeWidth={2.2} />;
        })}
        <circle cx="382" r="13" fill={line}/>
        <circle r="8" fill={line}/>
      </g>
    </svg>}
    <div style={{position:"absolute",left:110,right:110,top:50,display:"flex",alignItems:"center",gap:22,color,font:"bold 24px Menlo, monospace",letterSpacing:2}}>
      <svg width="61" height="38" viewBox="0 0 61 38">
        <path d="M0 19H13L21 5L32 33L42 11L48 19H61" stroke={line} strokeWidth="5" fill="none"/>
      </svg>
      SIGNAL OR FOLD
      <div style={{flex:1,height:2,background:color,opacity:.17}}/>
      <span style={{color:line}}>0{scene+1}</span> / 08
    </div>
  </>;
};
