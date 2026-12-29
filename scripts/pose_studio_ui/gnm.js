"use strict";

const gnmSkins = new Map();
async function gnmSurface(key, scene) {
  if (!gnmSkins.has(key)) {
    const skin = await json("/gnm/" + key);
    // The recording owns channel order, signals and masks. Only geometry changes.
    if (skin.sleeve) skin.sleeve = {...scene.skin.sleeve, ...skin.sleeve};
    gnmSkins.set(key, skin);
  }
  return gnmSkins.get(key);
}

function setupGNM() {
  const body = get("gnmBody"), open = get("gnmHead"), dialog = get("gnmDialog");
  if (location.hash === "#gnm") body.value = "google";
  body.onchange = async () => {
    const key = mode === "playback" ? get("clip").value : "body";
    const selected = generation, google = body.value === "google";
    body.disabled = true;
    try {
      const scene = await clip(key);
      const surface = google ? await gnmSurface(key, scene) :
        scene.skin?.sleeve ? scene.skin : selectedSurface(scene);
      if (generation !== selected || google !== (body.value === "google")) return;
      if (!ready || !surface || get("skinControls").hidden) {
        if (surface) display = "skin";
        await show(mode, true);
        return;
      }
      const raw = AnatomyGeometry.replaySkin(surface, scene.tracks, scene.times.length);
      window.poseRenderer.switchSkin(raw);
      nameSurface(raw);
      if (mode === "pose") queuePose();
    } catch (e) {
      if (generation !== selected) return;
      body.value = google ? "default" : "google";
      status(e.message, true);
    } finally { body.disabled = false; }
  };
  if (!configuration.gnm?.includes("head")) return;
  open.hidden = false;
  let panel;
  open.onclick = async () => {
    open.disabled = true;
    const selected = generation, playing = window.poseRenderer.isPlaying();
    window.poseRenderer.pause();
    try {
      if (!panel) panel = createGNMPanel(await json("/gnm/head"));
      if (generation !== selected) return;
      dialog.showModal();
      panel.render();
    } catch (e) {
      if (generation !== selected) return;
      if (playing) window.poseRenderer.play();
      status(e.message,true);
    }
    finally { open.disabled = false; }
  };
  get("gnmBack").onclick = () => dialog.close();
  dialog.onclose = () => panel?.pause();
}

// The local face panel uses the same WebGL2 runtime as Studio. No hosted scripts.
function createGNMPanel(data) {
  const canvas = get("gnmCanvas"), gl = canvas.getContext("webgl2",{alpha:true,antialias:true});
  if (!gl) throw Error("GNM Head needs WebGL2.");
  function array(s) {
    return new Float32Array(Uint8Array.from(atob(s), c=>c.charCodeAt(0)).buffer);
  }
  const base = array(data.points), faces = new Uint32Array(array(data.faces));
  const delta = array(data.deltas), expression = data.times && array(data.frames);
  const turns = data.times && array(data.rotations), count = data.controls.length;
  const pads = data.grids.flatMap(grid=>grid.indices.map((tri,i)=>[tri,grid.weights[i]]));
  for (const grid of data.grids)
    for (const fix of Object.values(grid.corrections)) fix.points = array(fix.points);
  const size = base.length, pos = new Float32Array(size+3*pads.length);
  const color = new Float32Array(pos.length), norms = new Float32Array(pos.length);
  color.set(array(data.colors));
  pads.forEach((_,i)=>color.set([.28,.88,.86],size+3*i));
  const program = gl.createProgram();
  function compile(type,code) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,"#version 300 es\n"+code);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
  }
  compile(gl.VERTEX_SHADER,`
    layout(location=0) in vec3 point;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 tint;
    uniform mat3 pose;
    uniform vec3 camera;
    uniform vec2 scale;
    out vec3 n; out vec3 albedo;
    void main(){
      float c=cos(camera.x),s=sin(camera.x),p=cos(camera.y),t=sin(camera.y);
      mat3 rot=mat3(1,0,0,0,p,t,0,-t,p)*mat3(c,0,-s,0,1,0,s,0,c)*pose;
      vec3 v=rot*(point-vec3(0.,259.,29.));
      n=rot*normal; albedo=tint;
      gl_Position=vec4(v.xy*scale,-v.z/500.,1.);
      gl_PointSize=camera.z;
    }`);
  compile(gl.FRAGMENT_SHADER,`
    precision highp float;
    in vec3 n; in vec3 albedo;
    out vec4 frag;
    uniform bool pad;
    void main(){
      vec3 N=normalize(n);
      if(pad){
        vec2 uv=gl_PointCoord*2.-1.;
        float d=dot(uv,uv);
        if(d>1.) discard;
        frag=vec4(d>.65?vec3(.04,.19,.21):albedo,1.); return;
      }
      if(N.z<0.) N=-N;
      vec3 key=normalize(vec3(-.56,.76,.61));
      float light=max(0.,dot(N,key));
      float edge=pow(1.-max(0.,N.z),3.);
      float spec=pow(max(0.,dot(N,normalize(key+vec3(0,0,1)))),30.);
      frag=vec4(albedo*(.56+.63*light)+vec3(.08,.12,.16)*edge+.062*spec,1.);
    }`);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const uniform = name=>gl.getUniformLocation(program,name);
  const buffers=[pos,norms,color].map((data,i)=>{
    const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW);
    gl.vertexAttribPointer(i,3,gl.FLOAT,false,0,0);gl.enableVertexAttribArray(i);return b;
  });
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,faces,gl.STATIC_DRAW);
  gl.enable(gl.DEPTH_TEST);
  const identity=[1,0,0,0,1,0,0,0,1], manual=new Float32Array(count);
  let yaw=0, pitch=0, zoom=1, frame=0, ticker=0, replay=!!data.times;
  let rotation=identity;
  const seek=get("gnmSeek"), play=get("gnmPlay"), padsOn=get("gnmPads");
  function draw() {
    const dpr=Math.min(2,window.devicePixelRatio||1);
    const w=Math.round(canvas.clientWidth*dpr), h=Math.round(canvas.clientHeight*dpr);
    if (!w||!h) return;
    if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
    const pixels=Math.min(w/278,h/339)*zoom;
    gl.viewport(0,0,w,h);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniform3f(uniform("camera"),yaw,pitch,Math.max(3,3.35*pixels));
    gl.uniform2f(uniform("scale"),2*pixels/w,2*pixels/h);
    gl.uniformMatrix3fv(uniform("pose"),false,rotation);
    gl.uniform1i(uniform("pad"),0);
    gl.drawElements(gl.TRIANGLES,faces.length,gl.UNSIGNED_INT,0);
    if(replay&&padsOn.checked&&data.flags[frame]){
      gl.uniform1i(uniform("pad"),1);
      gl.drawArrays(gl.POINTS,size/3,pads.length);
    }
  }
  function render() {
    const offset=frame*count;
    const coefs=replay?expression.subarray(offset,offset+count):manual;
    rotation=replay?turns.subarray(frame*9,frame*9+9):identity;
    pos.set(base);
    for(let i=0;i<count;i++) if(coefs[i])
      for(let k=0;k<size;k++)pos[k]+=coefs[i]*delta[i*size+k];
    norms.fill(0);
    for(let k=0;k<faces.length;k+=3){
      const a=3*faces[k],b=3*faces[k+1],c=3*faces[k+2];
      const x=pos[b]-pos[a],y=pos[b+1]-pos[a+1],z=pos[b+2]-pos[a+2];
      const X=pos[c]-pos[a],Y=pos[c+1]-pos[a+1],Z=pos[c+2]-pos[a+2];
      for(let j=k;j<k+3;j++){
        const i=faces[j]*3;
        norms[i]+=y*Z-z*Y;norms[i+1]+=z*X-x*Z;norms[i+2]+=x*Y-y*X;
      }
    }
    for(let k=0;k<size;k+=3){
      const d=Math.hypot(norms[k],norms[k+1],norms[k+2])||1;
      for(let i=k;i<k+3;i++)norms[i]/=d;
    }
    pads.forEach(([tri,weights],i)=>{
      for(let axis=0;axis<3;axis++){
        const k=size+3*i+axis;
        pos[k]=tri.reduce((v,id,j)=>v+weights[j]*pos[3*id+axis],0)+(axis===2?1.5:0);
      }
    });
    let gap=0, first=size;
    if(replay) for(const grid of data.grids){
      const fix=grid.corrections[frame];
      if(fix){
        gap=Math.max(gap,fix.gap);
        pos.set(fix.points,first);
        for(let j=2;j<fix.points.length;j+=3) pos[first+j]+=1.5;
      }
      first+=3*grid.indices.length;
    }
    [pos,norms].forEach((data,i)=>{
      gl.bindBuffer(gl.ARRAY_BUFFER,buffers[i]);gl.bufferSubData(gl.ARRAY_BUFFER,0,data);
    });
    if(replay){
      seek.value=frame;
      get("gnmTime").textContent=data.times[frame].toFixed(2)+" / "+data.times.at(-1).toFixed(2)+" s";
      get("gnmQuality").textContent=["Missing landmarks · neutral","Tracked · estimated expression",
        "Interpolated · estimated expression"][data.flags[frame]];
      if(gap&&padsOn.checked) get("gnmQuality").textContent+=
        " · Grid spacing correction · "+gap.toFixed(2)+" mm max shift";
    } else get("gnmQuality").textContent="Drag to orbit · scroll to zoom";
    draw();
  }
  const sliders=[["Jaw opening",0],["Left eyelid",1],["Right eyelid",2],["Smile",3,4],
                 ["Brow lift",5,6],["Lip pucker",7,8]];
  for(const [title,...indices] of sliders){
    const label=document.createElement("label"), range=document.createElement("input");
    range.type="range";range.min=0;range.max=100;range.value=0;
    range.oninput=()=>{for(const i of indices)manual[i]=range.value/100;render();};
    label.append(title,range);get("gnmSliders").append(label);
  }
  function pause(){cancelAnimationFrame(ticker);ticker=0;play.textContent="Play";}
  function mode(recorded){
    pause();replay=recorded;
    get("gnmSliders").hidden=replay;
    get("gnmManual").setAttribute("aria-pressed",String(!replay));
    get("gnmReplay").setAttribute("aria-pressed",String(replay));
    get("gnmTimeline").hidden=!replay;
    get("gnmPadsRow").hidden=!replay||!pads.length;
    get("gnmNote").textContent=replay?data.note:"Generic template · manual expression controls";
    render();
  }
  seek.max=(data.times?.length||1)-1;
  seek.oninput=()=>{pause();frame=Number(seek.value);render();};
  play.onclick=()=>{
    if(ticker){pause();return;}
    if(frame===data.times.length-1)frame=0;
    const start=performance.now(), offset=data.times[frame];
    play.textContent="Pause";
    function tick(now){
      const t=offset+(now-start)/1000, prev=frame;
      while(frame+1<data.times.length&&data.times[frame+1]<=t)frame++;
      if(frame!==prev)render();
      if(frame===data.times.length-1)pause();else ticker=requestAnimationFrame(tick);
    }
    render();ticker=requestAnimationFrame(tick);
  };
  get("gnmManual").onclick=()=>mode(false);
  get("gnmReplay").hidden=!data.times;
  get("gnmReplay").onclick=()=>mode(true);
  padsOn.onchange=render;
  get("gnmReset").onclick=()=>{pitch=yaw=0;zoom=1;draw();};
  canvas.onpointerdown=e=>canvas.setPointerCapture(e.pointerId);
  canvas.onpointermove=e=>{
    if(!canvas.hasPointerCapture(e.pointerId))return;
    yaw+=.009*e.movementX;pitch=Math.max(-1.45,Math.min(1.45,pitch+.009*e.movementY));draw();
  };
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.5,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));draw();};
  new ResizeObserver(draw).observe(canvas);
  mode(replay);
  return {render,pause};
}
