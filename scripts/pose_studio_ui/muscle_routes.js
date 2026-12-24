"use strict";

// Display paths for this right BodyParts3D atlas. No hand EMG, tendon force
// or independent finger drive is estimated here. Never feed these into scores.
const HandRoutes=(()=>{
  const names=["Thumb","Index","Middle","Ring","Little"];
  const fingers=[2,3,4,5];
  // Index by individual mesh, since several distinguishable muscles share
  // one MyoHand group. The second FDS head ends near the wrist.
  const branches={
    FMA38638:fingers,FMA38640:fingers,FMA38479:fingers,FMA38501:fingers,
    FMA38482:[1],FMA38516:[1],FMA38519:[1],FMA38522:[1],
    FMA38525:[2],FMA38504:[5]
  };
  const divided={
    FMA38638:fingers,FMA38479:fingers,FMA38501:fingers,
    FMA42402:[2,4,5],FMA42404:[2,3,3,4],FMA42398:fingers
  };
  function destinations(part){
    if(part.layer!=="muscles")return [];
    if(branches[part.id])return branches[part.id];
    if(divided[part.id])return [...new Set(divided[part.id])];
    if(["thenar_muscles_r","adductor_pollicis_r"].includes(part.group))return [1];
    if(part.group==="hypothenar_muscles_r")return [5];
    return [];
  }

  // Cut the three shared meshes across the proximal palm in bind space.
  // Label connected slips once, before skinning, in radial-to-ulnar order.
  // Zero = common trunk, -1 = unsupported fragment. Never reassign in a curl.
  function labels(part,pos,tri){
    const targets=destinations(part),order=divided[part.id];
    if(!targets.length)return null;
    const n=pos.length/3,out=new Int8Array(n);
    if(!order)return out.fill(targets.length===1?targets[0]:0);
    const parent=Int32Array.from({length:n},(_,i)=>i);
    function root(i){
      while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}
      return i;
    }
    const shared=!!branches[part.id];
    const eligible=i=>!shared||pos[3*i+1]<-40;
    for(let k=0;k<tri.length;k+=3){
      const a=tri[k],b=tri[k+1],c=tri[k+2];
      if(!eligible(a)||!eligible(b)||!eligible(c))continue;
      parent[root(b)]=root(a);parent[root(c)]=root(a);
    }
    const parts=new Map();
    for(let i=0;i<n;i++){
      if(!eligible(i))continue;
      out[i]=-1;
      const id=root(i);
      if(!parts.has(id))parts.set(id,{vertices:[],x:0});
      const group=parts.get(id);
      group.vertices.push(i);group.x+=pos[i*3];
    }
    // Reject tiny disconnected islands and fail closed on an unfamiliar mesh.
    const large=Array.from(parts.values()).filter(g=>g.vertices.length>=100);
    if(large.length!==order.length)return null;
    large.sort((a,b)=>a.x/a.vertices.length-b.x/b.vertices.length);
    large.forEach((g,k)=>{for(const i of g.vertices)out[i]=order[k]});
    return out;
  }

  function motion(track,times,i){
    const dt=times[i]-times[i-1];
    if(!(dt>0&&dt<=.2)||!Number.isFinite(track[i])||!Number.isFinite(track[i-1]))return null;
    return Math.min(1,Math.abs(track[i]-track[i-1])/dt/120);
  }

  // Relative display brightness. Motion can only attenuate an existing path.
  function project(parts,scores,selected=0,speeds=[]){
    const byId=new Map(scores.map(s=>[parts[s.index].id,s]));
    const hand=Array(6).fill(null),paths=new Map();
    for(const [id,targets] of Object.entries(branches)){
      const own=byId.get(id),other=id==="FMA38638"?byId.get("FMA38640"):null;
      const source=other&&(!own||other.level>own.level)?other:own;
      if(!source||!(source.level>0))continue;
      const levels=new Float32Array(6);
      for(const d of targets){
        if(selected&&selected!==d)continue;
        const emphasis=speeds[d]===undefined?1:.35+.65*(speeds[d]??0);
        const level=source.level*emphasis;
        levels[d]=level;
        levels[0]=Math.max(levels[0],level);
        if(!hand[d]||hand[d].level<level)hand[d]={level,source};
      }
      if(levels[0]>0)paths.set(id,levels);
    }
    return {paths,hand};
  }

  function paint(structures,result){
    const intrinsic=result.hand.map(h=>h?.level||0);
    for(const s of structures){
      if(!s.route)continue;
      const levels=branches[s.id]?result.paths.get(s.id):intrinsic;
      const attr=s.mesh.geometry.attributes.routeLevel;
      const values=attr.array;
      let changed=false;
      for(let i=0;i<values.length;i++){
        const v=Math.fround(levels?.[s.route[i]]||0);
        if(values[i]!==v){values[i]=v;changed=true}
      }
      if(changed)attr.needsUpdate=true;
    }
  }
  return {names,labels,destinations,motion,project,paint};
})();
