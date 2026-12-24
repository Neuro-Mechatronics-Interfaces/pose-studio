"use strict";

// Isolated from replay buffers. One outstanding request, bounded history and a
// separate watchdog so a stalled HTTP request cannot freeze a bright hand.
function liveMonitor(data, onFrame){
  const settings={
    udp:{port:50124,help:"Send emg.rms.v1 JSON to 127.0.0.1 with seq and rms_uv keyed by sleeve channel. No raw data or recording controls."},
    rhx:{port:5001,help:"Read-only RHX waveform socket. Enable only RHD wideband channels in RHX, in native order. Enter the exact sample rate and the complete column list. Start acquisition in RHX."},
    lsl:{name:"OpenEphys_EMG",help:"Use an exact LSL name. With a blank map, channel labels and µV units must be supplied by the outlet. Entering a map confirms that every raw input is in µV."},
    oe:{port:5556,name:"acquisition_board",help:"Open Ephys ZMQ DATA in µV, with heartbeat on the next port. Channel zero is the first entry in your map. Confirm the exact stream name."}
  };
  let source={kind:"udp",port:50124},running=false,generation=0,timer,watchdog;
  let last=0,history=[],prior=null,abort;
  const kind=el("sourceType"),dialog=el("sourceSetup");
  function populate(type){
    const value=source.kind===type?source:settings[type];
    const toggle=(id,visible,v)=>{
      const input=el(id);input.parentElement.hidden=!visible;input.disabled=!visible;
      input.required=visible;input.value=v??"";
    };
    toggle("wirePort",type!=="lsl",value.port);
    toggle("wireName",["oe","lsl"].includes(type),value.name);
    toggle("wireRate",type==="rhx",value.hz);
    el("wireLabels").value=value.labels||"";
    el("wireMapping").hidden=type==="udp";
    el("wireHelp").textContent=settings[type].help;
    el("sourceError").textContent="";
  }
  kind.onchange=()=>populate(kind.value);
  el("sourceOpen").onclick=()=>{kind.value=source.kind;populate(kind.value);dialog.showModal()};
  el("sourceCancel").onclick=()=>dialog.close();
  el("nominal").onclick=()=>{el("wireLabels").value=data.channels.join(", ")};
  el("sourceForm").onsubmit=e=>{
    e.preventDefault();
    const labels=el("wireLabels").value.trim();
    const used=labels.split(/[,\s]+/).filter(x=>x&&x!=="-");
    if((!used.length&&(labels||["rhx","oe"].includes(kind.value)))||
      new Set(used).size!==used.length||used.some(v=>!data.channels.includes(v))){
      el("sourceError").textContent="Enter unique reference channel labels in source order.";return;
    }
    source={kind:kind.value,port:+el("wirePort").value,name:el("wireName").value.trim(),
      hz:+el("wireRate").value,labels};
    dialog.close();start();
  };
  function receive(packet){
    const t=performance.now(),speeds=[];
    const values=Float32Array.from(data.channels,(_,i)=>packet.rms?.[i]??NaN);
    const bends=packet.bends||{};
    if(packet.revision!==prior?.revision){
      for(const [i,digit] of HandRoutes.names.entries()){
        const key=digit+(i?" PIP":" MCP");
        speeds[i+1]=HandRoutes.motion([prior?.bends[key],bends[key]],[prior?.t/1000,t/1000],1);
      }
      prior=packet.pose?{t,bends,speeds,revision:packet.revision}:null;
    }
    const valid=values.some(Number.isFinite);
    el("handState").dataset.on=String(!!packet.pose);
    el("handState").textContent=packet.poseStatus||"Hand unavailable";
    el("emgState").dataset.on=String(valid);
    el("emgState").textContent=(packet.emgStatus||"EMG unavailable")+
       (valid?" · "+values.filter(Number.isFinite).length+" contacts · "+packet.emgAge+" ms old":"");
    const frame={t,values,bends,pose:packet.pose,speeds:prior?.speeds||[]};
    history.push(frame);
    while(history.length>300||history[0].t<t-6000)history.shift();
    onFrame(frame);
  }
  function stop(){
    running=false;generation++;clearTimeout(timer);clearInterval(watchdog);
    abort?.abort();prior=null;history=[];el("disconnect").textContent="Resume inputs";
  }
  function start(){
    stop();running=true;last=performance.now();el("disconnect").textContent="Pause inputs";
    const id=generation;
    receive({emgStatus:"Connecting…",poseStatus:"Checking hand receiver…"});
    async function poll(){
      if(id!==generation)return;
      const began=performance.now();
      abort=new AbortController();
      const deadline=setTimeout(()=>abort.abort(),900);
      try{
        const r=await fetch("/api/muscle-live",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify(source),signal:abort.signal});
        const packet=await r.json();
        if(id!==generation)return;
        if(!r.ok)throw Error(packet.error||"Input error");
        last=performance.now();
        const delay=last-began;
        if(packet.emgAge+delay>500){delete packet.rms;packet.emgStatus="EMG delayed"}
        if(packet.poseAge+delay>500){delete packet.pose;delete packet.bends;packet.poseStatus="Hand delayed"}
        receive(packet);
      }catch(error){
        if(id===generation)receive({emgStatus:"Stream offline · "+error.message});
      }finally{
        clearTimeout(deadline);
        if(id===generation)timer=setTimeout(poll,Math.max(5,35-(performance.now()-began)));
      }
    }
    watchdog=setInterval(()=>{
      if(performance.now()-last>550)receive({emgStatus:"Waiting for Studio"});
    },150);
    poll();
  }
  el("disconnect").onclick=()=>{
    if(!running){start();return}
    stop();receive({emgStatus:"EMG paused",poseStatus:"Hand paused"});
  };
  function draw(contact,ceiling){
    const c=el("liveTrace"),ctx=c.getContext("2d"),w=c.clientWidth,h=c.clientHeight;
    if(!w||!h||!history.length)return;
    const d=Math.min(2,devicePixelRatio),key=el("liveJoint").value,now=history.at(-1);
    c.width=w*d;c.height=h*d;ctx.scale(d,d);
    el("liveChannel").textContent=data.channels[contact]+" · RMS";
    el("liveReading").textContent=fmt(now.values[contact]," µV");
    el("liveBend").textContent=fmt(now.bends[key],"°");
    ctx.fillStyle="#324454";
    for(let i=0;i<=6;i++)ctx.fillRect(i*w/6,0,1,h);
    for(const [y,color,read,max] of [[.47,"#71dcff",x=>x.values[contact],ceiling],[.94,"#f6c389",x=>x.bends[key],120]]){
      ctx.fillRect(0,y*h,w,1);ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.7;
      let prev;
      for(const point of history){
        const v=read(point);
        if(!Number.isFinite(v)){prev=null;continue}
        const x=w*(1-(now.t-point.t)/6000),p=h*(y-.42*Math.min(1,v/max));
        if(prev&&point.t-prev.t<250)ctx.lineTo(x,p);else ctx.moveTo(x,p);
        prev=point;
      }
      ctx.stroke();
    }
  }
  return {start,stop,draw};
}
