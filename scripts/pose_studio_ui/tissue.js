"use strict";

// Display-only corrections in millimetres. Recompute from the current pose
// each draw so seeking and reverse playback give the same surface.
const StudioTissue = (() => {
  function bindHand(skin, side) {
    const {tracks, weight, bone, rest, allFaces} = skin;
    const groups = new Int8Array(tracks.length), chains = [];
    const origin = id => {
      const m = skin.inverse.subarray(16*id, 16*id+16);
      return [0,4,8].map(j => -(m[j]*m[12]+m[j+1]*m[13]+m[j+2]*m[14]));
    };
    for (let d=1; d<=5; d++) {
      const names = d===1 ? ["firstmc","proximal_thumb","distal_thumb"] :
        [d+"proxph", "midph"+d, "distph"+d];
      const ids = names.map(k => tracks.indexOf("skin/"+k+"_"+side));
      if (ids.includes(-1)) return null;
      for (const id of ids) groups[id] = d;
      const [a,,c] = ids.map(origin);
      const axis = c.map((x,k)=>x-a[k]), length = Math.hypot(...axis);
      if (length < 10) return null;
      chains.push({a, axis:axis.map(v=>v/length), bins:new Map()});
    }
    // Use rings of the *surface*, since the centre of a bone need not lie
    // on the centreline of its soft tissue. Ring membership stays fixed.
    const nodes = new Map();
    for (let i=0; i<bone.length; i+=4) {
      let best=i, share=0;
      for (let j=i; j<i+4; j++) {
        if (weight[j]>weight[best]) best=j;
        if (groups[bone[j]]) share+=weight[j];
      }
      if (share<.02) continue;
      const d=groups[bone[best]], v=i/4*3;
      let contact=0;
      if (d) {
        const {a,axis,bins}=chains[d-1];
        const t=axis.reduce((sum,x,k)=>sum+x*(rest[v+k]-a[k]),0);
        const start=d===1 ? 22 : 9;
        contact=Math.min(1,Math.max(0,(t-start+3)/11));
        if (t>start && weight[best]>.45) {
          const k=Math.floor((t-start)/10);
          if (!bins.has(k)) bins.set(k,[]);
          bins.get(k).push(v);
        }
      }
      nodes.set(v,{v,d,contact,share,links:new Set()});
    }
    for (let i=0; i<allFaces.length; i+=3) for (let j=0; j<3; j++) {
      const row=nodes.get(3*allFaces[i+j]);
      if (row) for (let k=0;k<3;k++) if(k!==j) row.links.add(3*allFaces[i+k]);
    }
    const rings=chains.map(({bins})=>Array.from(bins).sort((a,b)=>a[0]-b[0])
      .map(row=>row[1]).filter(bin=>bin.length>=6));
    if (rings.some(r=>r.length<2)) return null;
    return {rings, nodes:[...nodes.values()].filter(row=>row.links.size).map(row=>({...row,links:[...row.links]}))};
  }

  function centreline(p, rings) {
    const centres=rings.map(bin=>[0,1,2].map(k=>bin.reduce((s,v)=>s+p[v+k],0)/bin.length));
    return centres.slice(1).map(([x,y,z],i)=>{
      const [a,b,c]=centres[i], u=x-a,v=y-b,w=z-c;
      return {a,b,c,u,v,w,inv:1/Math.max(1e-6,u*u+v*v+w*w)};
    });
  }

  function nearest(line,x,y,z,out) {
    let best=Infinity;
    for (const seg of line) {
      const {a,b,c,u,v,w,inv}=seg;
      const t=Math.min(1,Math.max(0,((x-a)*u+(y-b)*v+(z-c)*w)*inv));
      const X=a+t*u,Y=b+t*v,Z=c+t*w;
      const r=(X-x)**2+(Y-y)**2+(Z-z)**2;
      if (r<best) { best=r; out[0]=X;out[1]=Y;out[2]=Z; }
    }
    return best;
  }

  function fingers(p, hand, temp) {
    const lines=hand.rings.map(r=>centreline(p,r));
    const a=[0,0,0], b=[0,0,0];
    // A compliant contact plane between facing finger pads. Do not
    // force a solution when the estimated axes themselves have crossed.
    for (const {v,d,contact} of hand.nodes) {
      if (!contact) continue;
      const x=p[v],y=p[v+1],z=p[v+2];
      const r=nearest(lines[d-1],x,y,z,a);
      let lift=0,dx=0,dy=0,dz=0;
      for (let i=0;i<lines.length;i++) {
        if (i===d-1) continue;
        const q=nearest(lines[i],x,y,z,b);
        if (q>400) continue;
        const X=a[0]-b[0],Y=a[1]-b[1],Z=a[2]-b[2];
        const dist=Math.sqrt(X*X+Y*Y+Z*Z);
        const depth=((r-q)/Math.max(2,2*dist)+.55)*Math.min(1,(400-q)/120);
        if (depth<=lift) continue;
        lift=depth;
        const step=contact*Math.min(4.5,depth)/Math.max(5,dist);
        dx=X*step;dy=Y*step;dz=Z*step;
      }
      p[v]+=dx;p[v+1]+=dy;p[v+2]+=dz;
    }
    // Relax sharp folds over connected neighbours only, never through
    // space across the webbing or into a different finger.
    for (let pass=0;pass<4;pass++) {
      for (const {v,share,links} of hand.nodes) {
        let x=0,y=0,z=0;
        for (const j of links) {x+=p[j];y+=p[j+1];z+=p[j+2];}
        const alpha=.40*share;
        temp[v]=p[v]+alpha*(x/links.length-p[v]);
        temp[v+1]=p[v+1]+alpha*(y/links.length-p[v+1]);
        temp[v+2]=p[v+2]+alpha*(z/links.length-p[v+2]);
      }
      for (const {v} of hand.nodes) {
        p[v]=temp[v];p[v+1]=temp[v+1];p[v+2]=temp[v+2];
      }
    }
  }

  // MyoArm's right forearm routes. Their length changes are kinematic
  // estimates. Never assign a recorded electrode to a particular tendon.
  const armPath = id => /^(BRD|ECR[LB]|ECU|FCR|FCU|PL|PT|PQ|FD[SP][2-5]|EDC[2-5]|EDM|EIP|EPL|EPB|FPL|APL)_tendon$/.test(id);

  function bindForearm(skin, sleeve) {
    const {centers} = AnatomyGeometry.sleeveAnchors(sleeve,skin);
    const {tracks,bone,weight,rest}=skin;
    const forearm=tracks.map(k=>k==="skin/ulna_r" || k==="skin/radius_r");
    const rows=[];
    for (let i=0; i<bone.length; i+=4) {
      let share=0;
      for (let j=i;j<i+4;j++) if (forearm[bone[j]]) share+=weight[j];
      if (!share) continue;
      const v=3*i/4, near=[];
      let sum=0;
      centers.forEach(([x,y,z],id)=>{
        const d2=(rest[v]-x)**2+(rest[v+1]-y)**2+(rest[v+2]-z)**2;
        if (d2>=45**2) return;
        const w=(1-d2/45**2)**3;
        near.push({id,w});
        sum+=w;
      });
      rows.push({v,share,near,scale:1/Math.max(1,sum)});
    }
    return rows;
  }

  function forearmShape(p,rows,poses,rings,sleeve,frame) {
    const elbow=poses.get("skin/ulna_r"), wrist=poses.get("skin/lunate_r");
    if (!elbow || !wrist || !rings.length) return;
    const a=wrist[12]-elbow[12], b=wrist[13]-elbow[13], c=wrist[14]-elbow[14];
    const length2=a*a+b*b+c*c;
    if (length2<1) return;
    const level=sleeve && sleeve.channels.map((_,id)=>{
      const uv=AnatomyGeometry.amplitude(sleeve,id,frame);
      if (uv===null) return 0;
      const [lo,hi]=sleeve.scale;
      return Math.min(1,Math.max(0,(uv-lo)/(hi-lo)));
    });
    for (const {v,share,near,scale} of rows) {
      const x=p[v],y=p[v+1],z=p[v+2];
      const t=((x-elbow[12])*a+(y-elbow[13])*b+(z-elbow[14])*c)/length2;
      if (t<=.05 || t>=.95) continue;
      const dx=x-elbow[12]-a*t, dy=y-elbow[13]-b*t, dz=z-elbow[14]-c*t;
      const radial=Math.sqrt(dx*dx+dy*dy+dz*dz);
      if (radial<1) continue;
      // A smooth, bounded display envelope. Select the strongest facing
      // belly instead of adding overlapping flexor compartments together.
      let lift=0;
      for (const ring of rings) {
        const d2=(x-ring[0])**2+(y-ring[1])**2+(z-ring[2])**2;
        const influence=Math.max(0,1-d2/52**2);
        lift=Math.max(lift,(.22*ring[3]+ring[4])*influence**2);
      }
      // Optional local signal illustration. Missing samples contribute
      // nothing. Do not boost their neighbours to fill in the gap.
      let rms=0;
      if (level) for (const {id,w} of near) rms+=w*level[id];
      const fade=share*Math.sin(Math.PI*(t-.05)/.90)**2;
      const step=fade*Math.min(3,lift+1.8*rms*scale)/radial;
      p[v]+=step*dx; p[v+1]+=step*dy; p[v+2]+=step*dz;
    }
  }

  function bind(skin,sleeve) {
    if (skin?.profile!=="gnm-v4" || !skin.inverse) return null;
    const hands=["r","l"].map(side=>bindHand(skin,side)).filter(Boolean);
    const temp=new Float32Array(skin.positions.length);
    const arm=sleeve && bindForearm(skin,sleeve);
    return {apply() {
      for (const hand of hands) fingers(skin.positions,hand,temp);
      if (arm && this.rings?.length)
        forearmShape(skin.positions,arm,this.poses,this.rings,this.rms && sleeve,this.frame);
    }};
  }
  return {bind,armPath};
})();
