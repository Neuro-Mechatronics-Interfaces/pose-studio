"use strict";
const el=id=>document.getElementById(id);
const pressed=(id,on)=>el(id).setAttribute("aria-pressed",String(on));
const decode=(s,Type=Float32Array)=>new Type(Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer);
const load=async name=>{
  const r=await fetch("/muscle/"+name);
  if(!r.ok)throw Error("Unavailable "+name);
  return r.json();
};
const finite=Number.isFinite;
const neat=s=>s.charAt(0).toUpperCase()+s.slice(1);
const short=s=>neat(s.replace(/right /g,"").replace(/ of hand$/,"").replace(/^set of /,""));
const fmt=(v,suffix)=>finite(v)?v.toFixed(1)+suffix:"Gap";
function overlap(x,y){
  const rows=x.map((v,i)=>[i,v,y[i]]).filter(r=>r.every(finite));
  if(rows.length<30)return null;
  const sorted=j=>rows.map(r=>r[j]).sort((a,b)=>a-b);
  function quantile(arr,f){
    const k=(arr.length-1)*f;
    return arr[Math.floor(k)]+(arr[Math.ceil(k)]-arr[Math.floor(k)])*(k%1);
  }
  const angles=sorted(2),ex=quantile(sorted(1),.75),ey=quantile(angles,.75);
  if(quantile(angles,.9)-quantile(angles,.1)<5)return null;
  const hi=rows.filter(r=>r[1]>ex),lo=rows.filter(r=>r[1]<=ex);
  if(hi.length<6||lo.length<6||rows.filter(r=>r[2]>ey).length<6)return null;
  const hits=hi.filter(r=>r[2]>ey).map(r=>r[0]);
  return {n:rows.length,hi:hi.length,lo:lo.length,hits,other:lo.filter(r=>r[2]>ey).length,ex,ey};
}

// Filter the ranked list independently of the projection and optical signals.
function digitCandidate(label,joint){
  if(joint.startsWith("Thumb"))return /pollicis/.test(label);
  return /digitorum/.test(label)||
    (joint.startsWith("Index")&&/indicis/.test(label))||
    (joint.startsWith("Little")&&/digiti minimi/.test(label));
}

function traces(data,seek){
  const c=el("trace"),ctx=c.getContext("2d"),times=data.times;
  let start=0,end=1,drag=false;
  function at(e){
    const b=c.getBoundingClientRect();
    seek(start+(end-start)*Math.max(0,Math.min(1,(e.clientX-b.left)/b.width)));
  }
  c.onpointerdown=e=>{drag=true;c.setPointerCapture(e.pointerId);at(e)};
  c.onpointermove=e=>{if(drag)at(e)};
  c.onpointerup=c.onpointercancel=()=>{drag=false};
  return (frame,x,y,stats)=>{
    const w=c.clientWidth,h=c.clientHeight,dpr=Math.min(2,devicePixelRatio);
    if(!w||!h)return;
    c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);ctx.scale(dpr,dpr);
    const t=times[frame],span=Math.min(+el("window").value||times.at(-1),times.at(-1));
    start=Math.max(0,Math.min(t-span/2,times.at(-1)-span));end=start+span;
    const px=i=>(times[i]-start)*w/span,stack=(h-15)/2;
    ctx.font="11px Segoe UI";ctx.fillStyle="#91a7bd";ctx.strokeStyle="#2a4052";
    const tick=span<=4?1:span<=12?2:Math.ceil(span/60)*10;
    for(let at=Math.ceil(start/tick)*tick;at<end;at+=tick){
      const u=(at-start)/span*w;
      ctx.fillText(at+"s",u+3,h-2);ctx.fillRect(u,0,.3,h-16);
    }
    if(el("compare").open&&stats){
      ctx.fillStyle="#dea24a30";
      for(const i of stats.hits)ctx.fillRect(px(i),0,Math.max(1,px(Math.min(times.length-1,i+1))-px(i)),h-15);
    }
    const max=Math.max(1,...x.filter(finite));
    for(const [row,values,high,color] of [[0,x,max,"#71dcff"],[1,y,Math.max(100,...Array.from(y).filter(finite)),"#f6c389"]]){
      let active=false;
      const bottom=(row+1)*stack-3;
      ctx.fillStyle="#36485b";ctx.fillRect(0,bottom,w,1);
      ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.5;
      for(let i=0;i<values.length;i++){
        const u=px(i),val=values[i];
        if(u< -40||u>w+40||!finite(val)){active=false;continue}
        const v=bottom-val/high*(stack-8);
        if(active)ctx.lineTo(u,v);else ctx.moveTo(u,v);
        active=true;
      }
      ctx.stroke();
      ctx.fillStyle=color;
      if(finite(values[frame])){
        ctx.beginPath();ctx.arc(px(frame),bottom-values[frame]/high*(stack-8),3,0,2*Math.PI);ctx.fill();
      }
    }
    ctx.fillStyle="#e4f5ffbb";ctx.fillRect(px(frame),0,1,h-14);
  };
}

async function init(){
  el("back").onclick=()=>{if(parent===window)location.href="/";else parent.postMessage({type:"muscle-close"},location.origin)};
  const config=await load("config");
  const [atlas,data]=await Promise.all([load("atlas"),config.replay?load("replay"):null]);
  if(atlas.schema!==1||!atlas.parts?.length)throw Error("Unknown atlas format");
  const times=data?.times||[],N=times.length,C=data?.channels.length||0;
  const rms=data?decode(data.rms):null;
  if(data&&(rms.length!==N*C||data.pads.length!==C||data.quality.length!==N))throw Error("Mismatched recording");
  const manual={},layers={selected:-1,hidden:new Set(),isolate:false};
  let editing=!data,playing=false,frame=0,contact=0,trace,flat,signal,angles,stats,start,offset;
  const scene=createAtlas(el("view"),atlas,data,decode,pick,pad);
  const menu=el("structure");
  menu.add(new Option("All structures",-1));
  for(const [group,test] of [
    ["Forearm",forearmBelly],
    ["Intrinsic hand",s=>s.layer==="muscles"&&!forearmBelly(s)],
    ["Connective tissue",s=>s.layer==="connective"],["Skeleton",s=>s.layer==="bones"]]){
    const opt=document.createElement("optgroup");opt.label=group;
    atlas.parts.forEach((s,i)=>{if(test(s))opt.append(new Option(short(s.label),i))});
    menu.append(opt);
  }
  let scores=[],hasSignal=false,hand=[],live=false,sample=null,monitor;
  const currentRms=i=>live?sample?.values[i]:rms[frame*C+i];
  const digits=Object.keys(data?.tracks||{}).filter(key=>/ (MCP|PIP)$/.test(key)).map(key=>{
    const btn=document.createElement("button"),out=document.createElement("b");
    const name=key.split(" ")[0];
    btn.append(name,out);btn.title="Show "+key+" and related forearm muscles";
    btn.onclick=()=>{
      el("scope").value="digit";el("bend").value=key;
      const part=atlas.parts[layers.selected];
      if(part&&!HandRoutes.destinations(part).includes(HandRoutes.names.indexOf(name)+1))pick(-1);
      pad(contact);
    };
    el("digits").append(btn);
    return {name,btn,out,track:decode(data.tracks[key])};
  });
  const rows=Array.from({length:4},()=>{
    const btn=document.createElement("button"),name=document.createElement("span"),uv=document.createElement("b");
    btn.append(name,uv);el("leaders").append(btn);
    btn.onpointerdown=pause;
    btn.onclick=()=>{pause();pick(+btn.dataset.index)};
    return {btn,name,uv};
  });
  function updateProjection(){
    const enabled=!editing&&el("glow").checked&&el("project").checked;
    const active=el("scope").value==="digit"?HandRoutes.names.indexOf(el("bend").value.split(" ")[0])+1:0;
    const speeds=[];
    if(enabled&&el("emphasis").checked){
      for(const {name,track} of digits){
        const id=HandRoutes.names.indexOf(name)+1;
        speeds[id]=live?sample?.speeds[id]??null:HandRoutes.motion(track,times,frame);
      }
    }
    hand=scene.projectHand(enabled&&(!live||sample?.pose)?scores:[],active,speeds);
    el("emphasis").disabled=!enabled;
    el("routeKey").hidden=!enabled||!scores.length;
    el("routeTitle").textContent=(active?HandRoutes.names[active-1]:"Hand")+" projection"+
      (!hand.some(Boolean)?" · No signal":speeds.length?" · Motion":"");
  }
  function updateActivity(){
    const on=!editing&&el("glow").checked;
    el("heatKey").hidden=el("activity").hidden=!on;
    if(!on)return;
    const selected=layers.selected,part=atlas.parts[selected],digit=el("bend").value;
    for(const {btn,name,out,track} of digits){
      btn.setAttribute("aria-pressed",String(el("scope").value==="digit"&&digit.startsWith(name+" ")));
      const bend=live?sample?.bends[name+(name==="Thumb"?" MCP":" PIP")]:track[frame];
      out.textContent=finite(bend)?Math.round(bend)+"°":"—";
    }
    el("coverage").textContent=scores.length?scores.length+" estimates":"Unavailable";
    const ranked=el("scope").value==="all"?scores:scores.filter(s=>digitCandidate(atlas.parts[s.index].label,digit));
    rows.forEach(({btn,name,uv},rank)=>{
      const s=ranked[rank];
      btn.hidden=!s;
      if(!s)return;
      const label=short(atlas.parts[s.index].label);
      name.textContent=neat(label.replace(/^(.+) head of (.+)$/,"$2 · $1"));
      btn.title=label+" · "+s.support.length+" contacts";
      btn.dataset.index=s.index;
      btn.setAttribute("aria-pressed",String(s.index===selected));
      btn.style.setProperty("--level",s.level*100+"%");
      btn.style.setProperty("--heat","hsl("+Math.max(0,95*s.level-41)+" 94% 63%)");
      uv.textContent=Math.round(s.uv);
    });
    const evidence=el("evidence"),s=scores.find(v=>v.index===selected);
    evidence.replaceChildren();
    if(!scores.length){evidence.textContent=hasSignal?"No supported bellies":"No EMG at this frame";return}
    if(!part){
      if(!ranked.length)evidence.textContent="No supported candidates for "+digit;
      return;
    }
    if(!s){
      if(forearmBelly(part)){evidence.textContent="Insufficient nearby contacts";return}
      const links=HandRoutes.destinations(part).filter(d=>hand[d]);
      if(!links.length){evidence.textContent="Outside forearm belly coverage";return}
      const hint=document.createElement("span");hint.textContent="Illustrative links · Inspect forearm source";
      evidence.append(hint);
      for(const d of links){
        const {source}=hand[d],btn=document.createElement("button");
        btn.textContent=HandRoutes.names[d-1]+" → "+short(atlas.parts[source.index].label);
        btn.title=btn.textContent;btn.onpointerdown=pause;
        btn.onclick=()=>{pause();pick(source.index)};
        evidence.append(btn);
      }
      return;
    }
    const label=document.createElement("span");
    label.textContent=fmt(s.uv," µV")+" · "+s.support.length+" pads · strongest first";
    evidence.append(label);
    const power=({weight,i})=>weight*currentRms(i)**2;
    for(const {i} of s.support.slice().sort((a,b)=>power(b)-power(a))){
      const button=document.createElement("button");
      button.textContent=data.channels[i];button.title=data.electrodes[i]+" · "+fmt(currentRms(i)," µV");
      button.onpointerdown=pause;
      button.onclick=()=>{pause();pad(i)};
      evidence.append(button);
    }
  }
  function display(){
    for(const id of ["bones","muscles","paths"])layers[id]=el(id).checked;
    layers.opacity=+el("opacity").value/100;
    const selected=atlas.parts[layers.selected];
    pressed("isolate",layers.isolate);
    for(const id of ["isolate","hide","focus"])el(id).disabled=!selected;
    el("partName").textContent=selected?short(selected.label):"Right forearm & hand";
    el("partInfo").textContent=selected?selected.id+"  ·  "+(atlas.labels[selected.group]||neat(selected.layer)):
      atlas.parts.length+" structures  ·  BodyParts3D  ·  Select tissue to inspect";
    const paths=atlas.routes[selected?.group]||[];
    el("routes").textContent=selected?(paths.length?"MyoHand group · "+paths.map(t=>t.replace(/_r$/,"")).join(", "):
      "No direct MyoHand route assigned"):"";
    scene.layers(layers);updateActivity();
  }
  function pick(i){
    layers.selected=i;menu.value=String(i);
    layers.hidden.delete(i);
    if(i<0)layers.isolate=false;
    else {
      const p=atlas.parts[i];
      el(p.layer==="bones"?"bones":p.layer==="muscles"?"muscles":"paths").checked=true;
    }
    display();
  }
  menu.onchange=()=>pick(+menu.value);
  el("isolate").onclick=()=>{layers.isolate=!layers.isolate;display()};
  el("hide").onclick=()=>{layers.hidden.add(layers.selected);pick(-1)};
  el("resetLayers").onclick=()=>{
    layers.hidden.clear();for(const id of ["bones","muscles","paths"])el(id).checked=true;
    el("opacity").value=100;outputs();pick(-1);
  };
  for(const id of ["bones","muscles","paths","opacity"])el(id).oninput=display;
  function fit(name){
    el("views").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.view===name)));
    scene.fit(name,layers.selected);
  }
  el("views").querySelectorAll("button").forEach(b=>b.onclick=()=>fit(b.dataset.view));
  el("fit").onclick=()=>scene.fit();el("flip").onclick=scene.flip;
  el("expand").onclick=()=>{pressed("expand",document.querySelector("main").classList.toggle("wide"));scene.draw()};
  el("focus").onclick=()=>fit("focus");
  el("help").onclick=()=>{pause();el("about").showModal()};
  function outputs(){
    for(const range of document.querySelectorAll(".slider input")){
      range.nextElementSibling.textContent=range.dataset.custom?"mixed":range.value+(range.id==="limit"?"":range.id?"%":"°");
    }
    if(data)el("high").textContent=el("limit").value;
  }
  function addJoint(name,lo,hi,apply,target=el("joints")){
    const label=document.createElement("label"),control=document.createElement("input");
    label.className="slider";control.type="range";control.min=lo;control.max=hi;control.value=0;
    control.oninput=()=>{apply(+control.value);scene.pose(0,manual);outputs()};
    label.append(name,control,document.createElement("output"));target.append(label);
    return control;
  }
  for(const [label,key,min,max] of [["Forearm roll","radius_r/supination",-140,10],
    ["Wrist bend","hand_r/flexion",-50,55],["Deviation","hand_r/deviation",-15,30],
    ["Thumb spread","thumb_01_r/abduction",0,38],["Opposition","thumb_01_r/rotation",0,35]]){
    addJoint(label,min,max,v=>manual[key]=v);
  }
  const separate=document.createElement("details");
  const summary=document.createElement("summary");
  summary.textContent="Individual finger joints";
  separate.append(summary);
  for(const d of ["thumb","index","middle","ring","little"]){
    const keys=[1,2,3].map(i=>d+"_0"+i+"_r/flexion");
    const labels=d==="thumb"?["CMC","MCP","IP"]:["MCP","PIP","DIP"];
    const group=document.createElement("div");group.className="singleDigit";
    const curl=addJoint(neat(d)+" curl",0,d==="thumb"?40:80,v=>{
      [1,.92,.62].forEach((a,i)=>{
        sliders[i].value=Math.round(v*a);
        manual[keys[i]]=+sliders[i].value;
      });
      curl.removeAttribute("data-custom");
    });
    const sliders=keys.map((key,i)=>addJoint(neat(d)+" "+labels[i],i?0:-10,
      (d==="thumb"?[40,70,70]:[85,100,70])[i],v=>{
        manual[key]=v;
        curl.setAttribute("data-custom","true");
      },group));
    separate.append(group);
  }
  el("joints").append(separate);
  el("neutral").onclick=()=>{
    for(const input of el("joints").querySelectorAll("input")){input.value=0;input.removeAttribute("data-custom")}
    for(const k in manual)manual[k]=0;
    scene.pose(0,manual);outputs();
  };
  function pause(){playing=false;el("play").textContent="▶ Play"}
  function seekTime(t){
    let a=0,b=N-1;
    while(b-a>1){const m=(a+b)>>1;if(times[m]>t)b=m;else a=m}
    return Math.abs(times[a]-t)<Math.abs(times[b]-t)?a:b;
  }
  function jump(i){pause();frame=Math.min(N-1,Math.max(i,0));refresh()}
  function animate(stamp){
    if(!playing)return;
    const t=offset+(stamp-start)*parseFloat(el("speed").value)/1000;
    const next=seekTime(t);
    if(next!==frame){frame=next;refresh()}
    if(t>=times.at(-1))pause();else requestAnimationFrame(animate);
  }
  function toggle(){
    if(editing)return;
    if(playing){pause();return}
    if(frame===N-1)frame=0;
    playing=true;start=performance.now();offset=times[frame];el("play").textContent="Ⅱ Pause";
    requestAnimationFrame(animate);
  }
  function refresh(){
    if(live){
      if(!sample)return;
      const {values,pose}=sample,hi=+el("limit").value;
      hasSignal=values.some(finite);
      el("motion").textContent=pose?"Live · Right hand":"Reference pose · Awaiting right hand";
      el("value").textContent=fmt(values[contact]," µV");
      el("depth").hidden=true;
      scene.pose(0,pose||{},true);
      paint(values,0,hi);
      monitor.draw(contact,hi);
      return;
    }
    if(editing){
      if(scene.sleeve)scene.sleeve.shell.visible=scene.sleeve.surface.visible=false;
      scene.pose(0,manual);scores=scene.illuminate(null);updateProjection();updateActivity();
      el("motion").textContent="Manual · reference anatomy";return;
    }
    const values=rms.subarray(frame*C,(frame+1)*C),lo=data.rmsScale[0],hi=+el("limit").value;
    if(el("depth").dataset.sample!==frame+"/"+contact)el("depth").hidden=true;
    const quality=data.quality[frame],q=[];
    if(!(quality&4))q.push("Wrist held");
    if(!(quality&16))q.push("Partial digit fit");
    if(quality&64)q.push("Reconstructed landmarks");
    hasSignal=values.some(finite);
    if(!hasSignal)q.push("No EMG");
    el("motion").textContent=q.join(" · ")||"Optical fit · All digits";
    el("clock").textContent=times[frame].toFixed(2)+" s";el("seek").value=frame;
    el("clock").title="Capture "+data.frames[frame]+" / "+times.at(-1).toFixed(2)+" s";
    el("value").textContent=fmt(values[contact]," µV");
    el("angle").textContent=fmt(angles[frame],"°")+" optical";
    scene.pose(frame,null);
    paint(values,lo,hi);
    trace(frame,signal,angles,stats);
  }
  function paint(values,lo,hi){
    scores=scene.illuminate(el("glow").checked?values:null,lo,hi);
    updateProjection();
    el("floor").textContent=Math.round(lo)+" µV";el("ceiling").textContent=hi+" µV";
    updateActivity();
    scene.sleeve.paint(values,lo,hi,contact,el("dots").checked,el("heat").checked?+el("alpha").value/100:0);
    flat(values,lo,hi,contact);
  }
  function pad(i){
    contact=i;el("contact").value=i;el("strip").textContent=data.regions[data.groups[i]];
    if(live){el("liveJoint").value=el("bend").value;refresh();return}
    el("traceName").textContent=data.channels[i]+" · RMS";
    signal=times.map((_,j)=>rms[j*C+i]);
    angles=decode(data.tracks[el("bend").value]);
    stats=overlap(signal,angles);
    el("stats").textContent=stats?"High bend during high RMS · "+stats.hits.length+"/"+stats.hi+
      " ("+Math.round(100*stats.hits.length/stats.hi)+"%). Other frames · "+stats.other+"/"+stats.lo+
      " ("+Math.round(100*stats.other/stats.lo)+"%). Thresholds "+stats.ex.toFixed(1)+" µV and "+stats.ey.toFixed(1)+"°.":"Insufficient paired movement.";
    el("event").disabled=!stats?.hits.length;refresh();
  }
  function nextSegment(ids){
    const starts=ids.filter((v,i)=>!i||v>ids[i-1]+1);
    if(starts.length)jump(starts.find(k=>k>frame)??starts[0]);
  }
  if(data){
    // Start on an observed, relatively open hand with activity across the sleeve.
    let best=-Infinity;
    const pip=Object.entries(data.tracks).filter(([k])=>k.endsWith("PIP")).map(([,v])=>decode(v));
    for(let i=0;i<N;i++){
      if((data.quality[i]&95)!==31||pip.some(a=>!finite(a[i])||a[i]>34))continue;
      const samples=rms.subarray(i*C,(i+1)*C);
      const scaled=samples.map(v=>finite(v)?Math.max(0,Math.min(1,(v-data.rmsScale[0])/(data.rmsScale[1]-data.rmsScale[0]))):0);
      const mean=scaled.reduce((a,b)=>a+b,0)/C;
      const score=scaled.reduce((n,v)=>n+(v-mean)**2,0);
      if(score>best){best=score;frame=i}
    }
    if(best<=0)frame=Math.max(0,Math.floor(rms.findIndex(finite)/C));
    const slice=rms.subarray(frame*C,(frame+1)*C);
    const max=Math.max(...slice.filter(finite));
    contact=Math.max(0,slice.indexOf(max));
    el("session").textContent=data.name+" · "+C+" contacts";
    el("binding").textContent=data.binding;el("wiring").title=data.binding;
    el("seek").max=N-1;el("seek").oninput=()=>jump(+el("seek").value);
    el("speed").onchange=()=>{start=performance.now();offset=times[frame]};
    el("play").onclick=toggle;el("prev").onclick=()=>jump(frame-1);el("next").onclick=()=>jump(frame+1);
    el("nextValid").onclick=()=>nextSegment(times.map((_,i)=>i).filter(i=>finite(signal[i])));
    el("locate").onclick=()=>{
      pause();el("heat").checked=true;el("dots").checked=true;
      if(+el("alpha").value<40)el("alpha").value=86;
      fit("arm");refresh();scene.locate(contact);outputs();
    };
    el("under").onclick=()=>{
      pause();
      const hit=scene.underPad(contact);
      const out=el("depth");
      out.hidden=false;out.dataset.sample=frame+"/"+contact;
      if(!hit){out.textContent="No modeled surface within 36 mm.";return}
      if(hit.tendon)el("paths").checked=true;
      pick(hit.index);
      out.textContent=short(atlas.parts[hit.index].label)+(hit.tendon?" · tendon region":"")+
        " · "+hit.depth.toFixed(1)+" mm from fitted skin. Geometry only.";
    };
    el("event").onclick=()=>nextSegment(stats.hits);
    el("export").onclick=()=>{
      const keys=Object.keys(data.tracks),rows=["channel,nominal_pad,joint,paired_frames,high_rms_frames,overlap_frames,other_frames,other_high_bend,rms_q75_uv,bend_q75_deg"];
      for(const k of keys){
        const s=overlap(signal,decode(data.tracks[k]));
        if(s)rows.push([data.channels[contact],data.electrodes[contact],k,s.n,s.hi,s.hits.length,s.lo,s.other,s.ex,s.ey].join(","));
      }
      const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\r\n")],{type:"text/csv"}));
      a.download="movement-"+data.channels[contact]+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    };
    el("compare").ontoggle=()=>refresh();
    el("low").textContent=Math.round(data.rmsScale[0]);el("limit").value=Math.round(data.rmsScale[1]);
    data.channels.forEach((name,i)=>el("contact").add(new Option(name+" · "+data.electrodes[i],i)));
    el("contact").onchange=()=>pad(+el("contact").value);
    for(const key in data.tracks)el("bend").add(new Option(key,key));
    el("bend").value="Index PIP";el("bend").onchange=()=>pad(contact);
    for(const id of ["dots","alpha","limit","heat","window","glow","scope","project","emphasis"])el(id).oninput=refresh;
    trace=traces(data,t=>jump(seekTime(t)));flat=VizHeat.flat(data,el("map"),pad);
    new ResizeObserver(()=>{if(!editing&&!live)trace(frame,signal,angles,stats)}).observe(el("trace"));
    monitor=liveMonitor(data,value=>{if(live){sample=value;refresh()}});
    el("live").hidden=false;
    el("live").onclick=()=>mode(false,true);
    for(const key in data.tracks)el("liveJoint").add(new Option(key,key));
    el("liveJoint").onchange=()=>{el("bend").value=el("liveJoint").value;pad(contact)};
    pad(contact);
  }
  let replayLimit=el("limit").value,liveLimit=350;
  function mode(man,streaming=false){
    pause();monitor?.stop();
    if(live)liveLimit=el("limit").value;else replayLimit=el("limit").value;
    editing=man;live=streaming;sample=null;
    document.querySelector("main").classList.toggle("manual",man);
    el("electrical").hidden=man;el("timeline").hidden=man||live;el("editing").hidden=!man;
    el("livePanel").hidden=!live;
    for(const id of ["nextValid","under","compare"])el(id).hidden=live;
    pressed("manual",man);pressed("live",live);pressed("record",!man&&!live);
    scene.manual(man,live);
    if(data){
      el("limit").value=live?liveLimit:replayLimit;
      el("low").textContent=live?"0":Math.round(data.rmsScale[0]);
      el("session").textContent=live?"LIVE · Reference fit":data.name+" · "+C+" contacts";
      el("depth").hidden=true;outputs();
    }
    if(live){
      el("liveJoint").value=el("bend").value;
      monitor.start();
    }else if(data&&!man)pad(contact);
    else refresh();
  }
  el("record").hidden=!data;el("record").onclick=()=>mode(false);el("manual").onclick=()=>mode(true);
  document.oninput=outputs;
  document.onkeydown=e=>{
    if(el("about").open||e.target.matches("input,select")||editing||live)return;
    if(e.code==="Space"&&!e.target.matches("button")){e.preventDefault();toggle()}
    if(e.code==="ArrowRight")jump(frame+1);if(e.code==="ArrowLeft")jump(frame-1);
  };
  function leave(){
    pause();monitor?.stop();
    if(window.parent===window)location.href="/";
    else window.parent.postMessage({type:"muscle-close",time:live?null:times[frame],channel:data?.channels[contact]},location.origin);
  }
  el("back").onclick=leave;
  window.addEventListener("message",e=>{
    if(e.origin!==location.origin||e.source!==parent)return;
    if(e.data.type==="muscle-pause"){pause();monitor?.stop()}
    if(e.data.type==="muscle-open"&&data&&(live||e.data.live))mode(false,true);
    if(e.data.type==="muscle-seek"&&data&&finite(e.data.time)){
      frame=seekTime(e.data.time);const i=data.channels.indexOf(e.data.channel);
      if(i>=0)pad(i);mode(false);
    }
  });
  display();outputs();mode(editing,!!data&&location.hash==="#live");
  if(live)fit("arm");
  window.addEventListener("pagehide",()=>monitor?.stop());
  el("load").hidden=true;
  if(window.parent!==window)parent.postMessage({type:"muscle-ready"},location.origin);
}
init().catch(err=>{el("load").textContent="Muscle Viz could not start. "+err.message;console.error(err)});
