"use strict";

// These are spatial summaries of sleeve RMS, independent of the optical bend trace.
// mm throughout. Render the optional HandRoutes overlay separately.
function forearmBelly(part) {
  return part.layer==="muscles"&&!/thenar|adductor_pollicis|interossei|lumbrical/.test(part.group);
}

function localActivity(points,pads,values){
  const support=[];
  for(let i=0;i<pads.length;i++){
    if(!Number.isFinite(values[i])||values[i]<0)continue;
    const {pos,normal:n}=pads[i];
    let best=Infinity;
    for(const p of points){
      const x=pos.x-p.x,y=pos.y-p.y,z=pos.z-p.z;
      const r2=x*x+y*y+z*z;
      if(r2>26*26)continue;
      const depth=x*n.x+y*n.y+z*n.z;
      if(depth<0||depth>22)continue;
      const lateral2=Math.max(0,r2-depth*depth);
      if(lateral2>15*15)continue;
      best=Math.min(best,lateral2/49+depth*depth/100);
    }
    if(best<=4)support.push({i,weight:Math.exp(-.5*best)});
  }
  support.sort((a,b)=>b.weight-a.weight);
  support.length=Math.min(8,support.length);
  let power=0,sum=0,peak=-1,channel=-1;
  for(const {i,weight} of support){
    const term=weight*values[i]**2;
    power+=term;sum+=weight;
    if(term>peak){peak=term;channel=i}
  }
  if(support.length<2||sum<.6)return null;
  return {uv:Math.sqrt(power/sum),channel,support};
}

function createAtlas(canvas,atlas,data,decode,selectPart,selectPad) {
  const T=THREE,V=T.Vector3,Q=T.Quaternion,rad=Math.PI/180;
  const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true,powerPreference:"high-performance"});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.outputEncoding=T.sRGBEncoding;
  const stage=new T.Scene(),camera=new T.OrthographicCamera(-1,1,1,-1,1,3000);
  const key=new T.DirectionalLight(0xfff7ee,.84),rim=new T.DirectionalLight(0xb8d6ff,.52);
  stage.add(new T.HemisphereLight(0xe7efff,0xffd8c4,.38),key,rim);
  const joints=atlas.joints, rest=joints.map(j=>new V(...j.xyz));
  const idx=name=>joints.findIndex(j=>j.name===name);
  const idF=idx("forearm_r"),idH=idx("hand_r"),idR=idx("radius_r");
  const bones=rest.map(p=>{const b=new T.Bone();b.matrixWorld.makeTranslation(p.x,p.y,p.z);return b});
  const skeleton=new T.Skeleton(bones),centers=rest.map(p=>p.clone()),rot=rest.map(()=>new Q());
  const rotations=data?joints.map(j=>decode(data.rotations[j.name])):null;
  const axis=rest[idF].clone().normalize();
  const sleeve=data?VizHeat.sleeve(data,stage,decode):null;
  const tint=hex=>new T.Color(hex).convertSRGBToLinear();
  const ivory=tint(0xe7d7b6),cord=tint(0xc3d4dc);
  const structures=atlas.parts.map((s,i)=>{
    const geo=new T.BufferGeometry(),pos=decode(s.points),tri=decode(s.faces,Uint32Array);
    const ao=decode(s.visibility,Uint8Array);
    geo.setAttribute("position",new T.BufferAttribute(pos,3));
    geo.setAttribute("skinIndex",new T.BufferAttribute(decode(s.bones,Uint8Array),4));
    geo.setAttribute("skinWeight",new T.BufferAttribute(decode(s.weights),4));
    geo.setIndex(new T.BufferAttribute(tri,1));geo.computeVertexNormals();
    const bone=s.layer==="bones",tissue=s.layer==="muscles",colors=new Float32Array(pos.length);
    const base=tint([0xca4c44,0xb53736,0xcf5946,0xae393b,0xd96857,0xbc463c][i%6]);
    const long=/carpi|palmaris|digitorum|pollicis_longus|thumb_extensors|brachioradialis/.test(s.group);
    const blend=new Float32Array(pos.length/3),pt=new V(),color=new T.Color();
    const transition=/digitorum|pollicis_longus|thumb_extensors/.test(s.group)?65:39;
    for(let k=0;k<pos.length;k+=3){
      const y=pt.fromArray(pos,k).dot(axis);
      const mix=long?T.MathUtils.smoothstep(transition-y,-34,39):0;
      blend[k/3]=mix;
      if(bone) color.copy(ivory);
      else if(tissue)color.copy(base).lerp(cord,.94*mix);
      else color.copy(tint(0xb8d6d9));
      color.multiplyScalar(ao[k/3]/255).toArray(colors,k);
    }
    geo.setAttribute("color",new T.BufferAttribute(colors,3));
    geo.setAttribute("tendon",new T.BufferAttribute(blend,1));
    const route=HandRoutes.labels(s,pos,tri);
    geo.setAttribute("routeLevel",new T.BufferAttribute(new Float32Array(blend.length),1)
      .setUsage(T.DynamicDrawUsage));
    const mat=new T.MeshStandardMaterial({vertexColors:true,skinning:true,roughness:bone?.62:.49,
      metalness:0,side:T.DoubleSide});
    const uniforms={showTendon:{value:1},showMuscle:{value:1},highlight:{value:0},activity:{value:-1}};
    mat.onBeforeCompile=shader=>{
      Object.assign(shader.uniforms,uniforms);
      const vary="varying float vCord,vRoute; varying vec3 vRest;\n";
      shader.vertexShader=vary+"attribute float tendon,routeLevel;\n"+shader.vertexShader
        .replace("#include <begin_vertex>","#include <begin_vertex>\n vCord=tendon; vRoute=routeLevel; vRest=position;");
      shader.fragmentShader=vary+"uniform float showTendon,showMuscle,highlight,activity,intrinsic;\n"+shader.fragmentShader
        .replace("#include <color_fragment>",`#include <color_fragment>
          if((vCord>.55 && showTendon<.5)||(vCord<=.55 && showMuscle<.5)) discard;
          vec3 d = vRest*.95;
          float f = d.x*4.1 + d.z*2.8 + sin(d.y*.042)*2.5;
          float fade = 1.-smoothstep(.5,3.,fwidth(f));
          float striation = (.04*sin(f)+.023*sin(2.31*f+.08*d.y))*fade;
          diffuseColor.rgb *= 1.+striation;
          if(activity < -1.5) {
            diffuseColor.rgb = mix(diffuseColor.rgb,vec3(.235,.192,.18)*clamp(diffuseColor.r*2.5,.24,1.),
                                   1.-smoothstep(.03,.52,vCord));
          }
          if(activity >= 0.) {
            float a = clamp(activity,0.,1.);
            float belly = 1.-smoothstep(.03,.52,vCord);
            vec3 heat = mix(vec3(.055,.098,.16),vec3(.94,.015,.038),smoothstep(.04,.37,a));
            heat = mix(heat,vec3(1.,.28,.015),smoothstep(.31,.65,a));
            heat = mix(heat,vec3(1.,.89,.18),smoothstep(.63,1.,a));
            float shading = clamp(diffuseColor.r*2.5,.24,1.);
            diffuseColor.rgb = mix(diffuseColor.rgb,heat*shading*(1.+striation),belly);
            totalEmissiveRadiance += heat*belly*a*.32*shading;
          }
          float mask = mix(smoothstep(.16,.62,vCord),1.,intrinsic);
          float light = sqrt(max(0.,vRoute))*smoothstep(0.,.055,vRoute)*mask;
          if(light>0.){
            vec3 ink = mix(vec3(.39,.04,.98),vec3(.015,.84,.43),intrinsic);
            vec3 peak = mix(vec3(1.,.19,.86),vec3(.49,1.,.76),intrinsic);
            vec3 pathColor = mix(ink,peak,smoothstep(.38,1.,light));
            float shade = clamp(diffuseColor.r*3.,.35,1.);
            diffuseColor.rgb = mix(diffuseColor.rgb,pathColor*shade,min(1.,light*2.3));
            totalEmissiveRadiance += pathColor*shade*light*.66;
          }
          diffuseColor.rgb = mix(diffuseColor.rgb,vec3(.08,.84,1.),highlight*((activity>=0.||light>0.)?.19:.76));`);
    };
    const mesh=new T.SkinnedMesh(geo,mat);
    mesh.bind(skeleton,new T.Matrix4());mesh.bindMode="detached";
    mesh.frustumCulled=false;mesh.userData.index=i;
    // Raycasting still consults the bind sphere before evaluating skinned triangles.
    geo.computeBoundingSphere();geo.boundingSphere.radius+=430;
    stage.add(mesh);
    // Sample only the estimated belly in bind space, then skin those points on each frame.
    const indices=[];
    if(forearmBelly(s)){
      for(let k=0;k<blend.length;k++){
        if(blend[k]<.08 && pt.fromArray(pos,3*k).dot(axis)>0)indices.push(k);
      }
    }
    const stride=Math.max(1,Math.ceil(indices.length/240));
    const samples=indices.filter((_,k)=>k%stride===0).map(k=>({k,p:new V()}));
    uniforms.intrinsic={value:+(tissue&&!forearmBelly(s))};
    return {...s,mesh,uniforms,bone,tissue,long,samples,route};
  });
  // Show occluded portions of the same skinned tendon, independent of picking.
  // Keep the depth pass faint in the overview and stronger for a single digit.
  const traceMaterial=new T.MeshBasicMaterial({
    color:0xc35aff,skinning:true,transparent:true,opacity:.24,depthWrite:false,
    depthFunc:T.GreaterDepth,side:T.FrontSide
  });
  traceMaterial.onBeforeCompile=shader=>{
    shader.vertexShader="attribute float tendon,routeLevel; varying float vTrace;\n"+shader.vertexShader
      .replace("#include <begin_vertex>","#include <begin_vertex>\n vTrace=routeLevel*smoothstep(.55,.8,tendon);");
    shader.fragmentShader="varying float vTrace;\n"+shader.fragmentShader
      .replace("#include <color_fragment>",`#include <color_fragment>
        if(vTrace<=0.)discard;
        diffuseColor.a*=min(1.,sqrt(vTrace)*1.8)*smoothstep(0.,.055,vTrace);`);
  };
  const traces=structures.filter(s=>s.route&&s.long).map(s=>{
    const path=new T.SkinnedMesh(s.mesh.geometry,traceMaterial);
    path.bind(skeleton,new T.Matrix4());path.bindMode="detached";
    path.visible=false;path.frustumCulled=false;path.renderOrder=3;
    stage.add(path);
    return {s,path};
  });
  // A faint second pass reveals the selected structure through occluding tissue.
  const ghost=new T.SkinnedMesh(structures[0].mesh.geometry,new T.MeshBasicMaterial({
    color:0x42dafa,skinning:true,transparent:true,opacity:.26,depthWrite:false,
    depthFunc:T.GreaterDepth,side:T.FrontSide
  }));
  ghost.bind(skeleton,new T.Matrix4());ghost.bindMode="detached";
  ghost.frustumCulled=false;ghost.visible=false;ghost.renderOrder=3;stage.add(ghost);
  function layers(state){
    const {selected,isolate,hidden,bones,muscles,paths,opacity}=state;
    structures.forEach((s,i)=>{
      const active=i===selected, mat=s.mesh.material, u=s.uniforms;
      const context=active||!isolate||s.bone;
      s.mesh.visible=!hidden.has(i)&&context&&(s.bone?bones:s.tissue?(muscles||s.long&&paths):paths);
      u.showTendon.value=+paths;u.showMuscle.value=+(muscles||!s.tissue);
      u.highlight.value=+active;
      mat.emissive.setHex(active?0x003346:0);
      mat.opacity=active||s.bone?1:opacity;
      if(!mat.opacity)s.mesh.visible=false;
      mat.transparent=mat.opacity<1;mat.depthWrite=!mat.transparent;
      s.mesh.renderOrder=mat.transparent?2:0;
    });
    const active=structures[selected];
    ghost.visible=!!active?.mesh.visible && (!active.long || (muscles&&paths));
    if(ghost.visible)ghost.geometry=active.mesh.geometry;
    draw();
  }
  function projectHand(scores,digit,speeds){
    const result=HandRoutes.project(structures,scores,digit,speeds);
    HandRoutes.paint(structures,result);
    traceMaterial.opacity=digit ? .46 : .19;
    for(const {s,path} of traces)path.userData.lit=result.paths.has(s.id);
    draw();
    return result.hand;
  }
  function illuminate(values,lo,hi){
    const pads=values?.some(Number.isFinite)?data.pads.map((_,i)=>{
      const pad=sleeve.contact(i);
      pad.pos.addScaledVector(pad.normal,-1.4);
      return pad;
    }):null;
    const scores=[];
    structures.forEach(({samples,mesh,uniforms,tissue},index)=>{
      uniforms.activity.value=pads&&tissue?-2:-1;
      if(!pads||!samples.length)return;
      const points=samples.map(({k,p})=>mesh.boneTransform(k,p.fromBufferAttribute(mesh.geometry.attributes.position,k)));
      const result=localActivity(points,pads,values);
      if(!result)return;
      const level=T.MathUtils.clamp((result.uv-lo)/Math.max(1,hi-lo),0,1);
      uniforms.activity.value=level;
      scores.push({...result,index,level});
    });
    draw();
    return scores.sort((a,b)=>b.uv-a.uv);
  }
  const root=new Q(),jointOffset=new V(),scale=new V(1,1,1);
  function pose(frame,manual,live=false){
    for(const [i,j] of joints.entries()){
      const parent=j.parent;
      if(!manual)rot[i].fromArray(rotations[i],frame*4).normalize();
      else{
        rot[i].identity();
        const target=j.ease?joints[idx(j.ease.of)]:j;
        for(const [label,vec] of Object.entries(target.axes)){
          const degrees=manual[target.name+"/"+label]||0;
          if(degrees)rot[i].multiply(new Q().setFromAxisAngle(new V(...vec).normalize(),degrees*rad*(j.ease?.share??1)));
        }
      }
      if(parent<0)centers[i].copy(rest[i]);
      else{
        jointOffset.subVectors(rest[i],rest[parent]).applyQuaternion(rot[parent]);
        centers[i].copy(centers[parent]).add(jointOffset);
        rot[i].premultiply(rot[parent]);
      }
    }
    root.copy(rot[idF]).invert();
    const elbow=centers[idF].clone();
    bones.forEach((b,i)=>{
      centers[i].sub(elbow).applyQuaternion(root).add(rest[idF]);
      rot[i].premultiply(root);
      b.matrixWorld.compose(centers[i],rot[i],scale);
    });
    skeleton.update();
    if(sleeve&&(!manual||live))sleeve.update(frame,centers[idH],centers[idF],rot[idR],live);
    draw();
  }
  let view="arm",focusIndex=-1,yaw=-1.25,pitch=-.12,zoom=1,panX=0,panY=0,manualMode=false,liveMode=false;
  const distal=axis.clone().negate(),baseUp=new V(0,0,1).cross(distal).normalize();
  const basis=new T.Matrix4(), tmp=new V(),center=new V();
  // Retain the world-space pivot, viewing limits and roll until an explicit fit.
  const roll=new Q(),pivot=new V(),box=new V();
  let pending=false,needsFit=true;
  function draw(){
    if(!pending){pending=true;requestAnimationFrame(render)}
  }
  function render(){
    pending=false;
    const W=canvas.clientWidth,H=canvas.clientHeight;
    if(!W||!H)return;
    if(Math.abs(canvas.width-W*renderer.getPixelRatio())>1||Math.abs(canvas.height-H*renderer.getPixelRatio())>1)
      renderer.setSize(W,H,false);
    const target=structures[focusIndex];
    if(needsFit)roll.copy(rot[idR]);
    const right=distal.clone().applyQuaternion(roll);
    const up=baseUp.clone().applyQuaternion(roll).applyAxisAngle(right,yaw);
    right.applyAxisAngle(up,pitch);
    const normal=right.clone().cross(up).normalize();
    const tilt=view==="arm"?-.26:-.32;
    right.applyAxisAngle(normal,tilt);up.applyAxisAngle(normal,tilt);
    basis.makeBasis(right,up,normal);
    camera.quaternion.setFromRotationMatrix(basis);
    if(needsFit){
      const extent=new T.Box3();
      for(const s of structures){
        if(view==="focus"&&s!==target)continue;
        if(view==="hand"&&s.group!=="hand_bones_r")continue;
        if(view==="wrist"&&!s.bone)continue;
        if(view==="arm"&&!s.bone&&!s.long)continue;
        const geom=s.mesh.geometry,attr=geom.attributes.position;
        const stride=Math.max(1,Math.floor(attr.count/(view==="focus"?700:80)));
        for(let k=0;k<attr.count;k+=stride){
          tmp.fromBufferAttribute(attr,k);
          if(view==="wrist"&&Math.abs(tmp.dot(axis))>70)continue;
          s.mesh.boneTransform(k,tmp);
          extent.expandByPoint(new V(tmp.dot(right),tmp.dot(up),tmp.dot(normal)));
        }
      }
      if(extent.isEmpty())extent.set(new V(-200,-200,-200),new V(200,200,200));
      extent.getSize(box);
      extent.getCenter(pivot).applyMatrix4(basis);
      needsFit=false;
    }
    const margin=view==="arm"?1.15:1.24;
    const height=margin*Math.max(30,box.y*H/Math.max(80,H-122),box.x*H/W)/zoom;
    const width=height*W/H;
    center.copy(pivot);
    center.addScaledVector(up,panY*height).addScaledVector(right,panX*width);
    camera.position.copy(center).addScaledVector(normal,1250);
    Object.assign(camera,{left:-width/2,right:width/2,top:height/2,bottom:-height/2});
    camera.updateProjectionMatrix();
    key.position.copy(normal).multiplyScalar(3).addScaledVector(up,3).addScaledVector(right,-1.6);
    rim.position.copy(normal).multiplyScalar(-1).addScaledVector(right,2).addScaledVector(up,-1);
    for(const {s,path} of traces){
      path.visible=!!path.userData.lit&&s.mesh.visible&&!!s.uniforms.showTendon.value&&s.mesh.material.opacity===1;
    }
    renderer.render(stage,camera);
  }
  function fit(next=view,id=focusIndex){
    view=next;focusIndex=id;needsFit=true;
    zoom=1;panX=panY=0;
    yaw=manualMode||liveMode ? -.21 : -1.25;
    pitch=manualMode||liveMode ? .12 : -.12;draw();
  }
  const ray=new T.Raycaster();
  function locate(i){
    if(!sleeve||manualMode)return;
    fit("arm");
    const n=sleeve.contact(i).normal;
    const roll=rot[idR],dir=distal.clone().applyQuaternion(roll);
    const north=baseUp.clone().applyQuaternion(roll);
    const face=dir.clone().cross(north);
    yaw=Math.atan2(-n.dot(north),n.dot(face));pitch=0;
    draw();
  }
  function underPad(i){
    if(!sleeve||manualMode)return null;
    const {pos,normal}=sleeve.contact(i);
    // Start at the fitted skin. The +1.4 mm display lift only prevents z-fighting.
    const origin=pos.clone().addScaledVector(normal,-1.4);
    const inward=new T.Raycaster(origin,normal.negate(),0,36);
    const hit=inward.intersectObjects(structures.map(s=>s.mesh))[0];
    if(!hit)return null;
    const index=hit.object.userData.index,s=structures[index];
    const tendon=s.long&&s.mesh.geometry.attributes.tendon.getX(hit.face.a)>.55;
    return {index,tendon,depth:hit.distance};
  }
  function pick(e){
    const b=canvas.getBoundingClientRect();
    ray.setFromCamera(new T.Vector2(2*(e.clientX-b.left)/b.width-1,1-2*(e.clientY-b.top)/b.height),camera);
    if(sleeve?.surface.visible){
      const hit=ray.intersectObject(sleeve.surface)[0];
      if(hit){
        const index=sleeve.lookup(hit.uv);
        if(index>=0){selectPad(index);return;}
      }
    }
    const hits=ray.intersectObjects(structures.filter(s=>s.mesh.visible).map(s=>s.mesh));
    for(const hit of hits){
      const s=structures[hit.object.userData.index];
      const distal=s.mesh.geometry.attributes.tendon.getX(hit.face.a)>.55;
      if((distal?s.uniforms.showTendon:s.uniforms.showMuscle).value){
        selectPart(hit.object.userData.index);return;
      }
    }
    selectPart(-1);
  }
  let drag;
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointerdown=e=>{
    drag={x:e.clientX,y:e.clientY,yaw,pitch,panX,panY,pan:e.button===2||e.shiftKey};
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    const x=e.clientX-drag.x,y=e.clientY-drag.y;
    if(drag.pan){panX=drag.panX-x/canvas.clientWidth;panY=drag.panY+y/canvas.clientHeight}
    else{yaw=drag.yaw+y*.012;pitch=drag.pitch-x*.009}
    draw();
  };
  canvas.onpointerup=e=>{
    if(drag&&!drag.pan&&Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4)pick(e);
    drag=null;
  };
  canvas.onpointercancel=()=>{drag=null};
  canvas.ondblclick=()=>fit();
  canvas.onwheel=e=>{e.preventDefault();zoom=T.MathUtils.clamp(zoom*Math.exp(-e.deltaY*.0014),.38,9);draw()};
  new ResizeObserver(draw).observe(canvas);
  return {pose,layers,fit,draw,sleeve,illuminate,projectHand,underPad,locate,flip(){yaw+=Math.PI;draw()},manual(v,streaming){
    manualMode=v;liveMode=streaming;draw()
  }};
}
