"use strict";
const VizHeat = (() => {
  const colors = ["1236b8","008cfb","00d8dc","42ef89","ffe940","ff8926","fb302b"]
    .map(s=>s.match(/../g).map(v=>parseInt(v,16)));
  const gray=[95,108,125];
  const lut=Array.from({length:256},(_,i)=>{
    const u=i*6/255,j=Math.min(5,Math.floor(u));
    return colors[j].map((c,k)=>Math.round(c+(colors[j+1][k]-c)*(u-j)));
  });
  const clamp=x=>Math.max(0,Math.min(1,x));
  const shade=(v,lo,hi)=>Number.isFinite(v)?lut[Math.round(255*clamp((v-lo)/(hi-lo)))]:gray;
  function kernel(groups,xy,pads,width,height,metric,wrap) {
    // Each patch uses only contacts of the nearest strip. Weights are fixed in
    // sleeve coordinates so gaps never pull a neighboring board into a patch.
    const pitch=groups.map((g,i)=>Math.min(...groups.map((h,j)=>i===j||h!==g?Infinity:
      Math.hypot(xy[i][0]-xy[j][0],xy[i][1]-xy[j][1]))));
    const cells=new Array(width*height);
    pads.forEach(([x,y],i)=>{
      const [sx,sy]=metric(i),p=pitch[i];
      if(!(p>0&&Number.isFinite(p)))throw Error("Invalid spacing within strip");
      const rx=1.65*p/sx,ry=1.65*p/sy;
      for(let r=Math.max(0,Math.floor(y-ry));r<=Math.min(height-1,y+ry);r++){
        for(let col=Math.floor(x-rx);col<=x+rx;col++){
          if(!wrap&&(col<0||col>=width))continue;
          const dis=((col-x)*sx)**2+((r-y)*sy)**2;
          if(dis>2.7225*p*p)continue;
          const k=r*width+(col+width)%width;
          const cell=cells[k]??={nearest:i,dist:Infinity,items:[]};
          if(dis<cell.dist){cell.nearest=i;cell.dist=dis;}
          cell.items.push([i,Math.exp(-dis/(2*(.52*p)**2))]);
        }
      }
    });
    const list=[];
    cells.forEach(({nearest,dist,items},k)=>{
      const p=pitch[nearest],d=Math.sqrt(dist)/p;
      list.push({offset:k*4,nearest,d,fade:clamp((1.27-d)*2.65),
        items:items.filter(([i])=>groups[i]===groups[nearest])});
    });
    return (data,values,lo,hi,selected,dots)=>{
      for(const q of list){
        let den=0,num=0,lost=0;
        for(const [i,w] of q.items){
          if(Number.isFinite(values[i])){den+=w;num+=values[i]*w;}else lost+=w;
        }
        const missing=lost>=den||!Number.isFinite(values[q.nearest]);
        let c=missing?gray:shade(num/den,lo,hi),opacity=q.fade;
        if(dots&&q.d<.25){
          c=q.d>.17?[16,31,48]:q.d>.12?[231,240,251]:shade(values[q.nearest],lo,hi);
          opacity=1;
        }
        if(q.nearest===selected&&q.d>.28&&q.d<.48){
          c=q.d<.34||q.d>.43?[12,20,32]:[255,255,255];opacity=1;
        }
        const i=q.offset;
        data[i]=c[0];data[i+1]=c[1];data[i+2]=c[2];data[i+3]=Math.round(255*opacity);
      }
    };
  }

  function flat(data,canvas,pick){
    const w=850,h=490,ys=data.xy.map(p=>p[1]),top=Math.max(...ys),bottom=Math.min(...ys);
    const groups=data.regions.map((_,i)=>data.xy.filter((p,j)=>data.groups[j]===i).map(p=>p[0]));
    const span=(w-70)/(top-bottom),step=h/groups.length;
    const pads=data.xy.map(([x,y],i)=>{
      const g=data.groups[i],xs=groups[g];
      return [35+(top-y)*span,(g+.5)*step+(x-(Math.min(...xs)+Math.max(...xs))/2)*3.4];
    });
    const field=kernel(data.groups,data.xy,pads,w,h,()=>[1/span,1/3.4],false);
    canvas.width=w;canvas.height=h;
    const ctx=canvas.getContext("2d"),im=ctx.createImageData(w,h);
    canvas.onclick=e=>{
      const box=canvas.getBoundingClientRect(),u=(e.clientX-box.left)*w/box.width,v=(e.clientY-box.top)*h/box.height;
      const d=pads.map(([x,y])=>Math.hypot(u-x,v-y)),min=Math.min(...d);
      if(min<step*.49)pick(d.indexOf(min));
    };
    return (values,lo,hi,sel)=>{
      field(im.data,values,lo,hi,sel,true);
      ctx.putImageData(im,0,0);
      for(let k=1;k<groups.length;k++)ctx.clearRect(0,k*step-5,w,10);
    };
  }

  function sleeve(data,stage,decode){
    const rows=data.stations.length,cols=data.columns,n=rows*(cols+1);
    const radii=decode(data.fitRadius,Uint8Array),turns=decode(data.unwrappedTurn);
    const w=768,h=640,pixels=new Uint8Array(w*h*4);
    const texture=new THREE.DataTexture(pixels,w,h,THREE.RGBAFormat);
    texture.encoding=THREE.sRGBEncoding;
    texture.magFilter=texture.minFilter=THREE.LinearFilter;
    texture.wrapS=THREE.RepeatWrapping;texture.needsUpdate=true;
    const coords=data.pads.map(([r,c])=>[w*c/cols,h*r/(rows-1)]);
    const field=kernel(data.groups,data.xy,coords,w,h,i=>{
      const [r,c]=data.pads[i],idx=Math.round(r)*cols+Math.round(c)%cols;
      return [2*Math.PI*radii[idx]*data.resolutionMm/w,
        (data.stations.at(-1)-data.stations[0])*data.sizeMm/h];
    },true);
    const g=new THREE.BufferGeometry(),v=new THREE.BufferAttribute(new Float32Array(3*n),3);
    const uv=new THREE.BufferAttribute(new Float32Array(2*n),2),tri=[];
    for(let r=0;r<rows;r++)for(let c=0;c<=cols;c++){
      const a=r*(cols+1)+c,b=a+cols+1;
      uv.setXY(a,c/cols,r/(rows-1));
      if(r<rows-1&&c<cols)tri.push(a,a+1,b,a+1,b+1,b);
    }
    g.setIndex(tri);g.setAttribute("position",v);g.setAttribute("uv",uv);
    const surface=new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:texture,transparent:true,
      depthWrite:false,side:data.sign>0?THREE.FrontSide:THREE.BackSide,alphaTest:.02}));
    surface.renderOrder=5;surface.frustumCulled=false;stage.add(surface);
    const shell=new THREE.Mesh(g,new THREE.MeshBasicMaterial({color:0x92b7ca,
      transparent:true,opacity:.15,depthWrite:false,side:surface.material.side}));
    shell.frustumCulled=false;shell.renderOrder=4;stage.add(shell);
    const radial=new THREE.Vector3().fromArray(data.referenceRadial);
    function update(frame,wrist,elbow,radiusRotation,live=false){
      const axis=elbow.clone().sub(wrist).normalize();
      const fore=radial.clone().addScaledVector(axis,-radial.dot(axis)).normalize();
      const around=axis.clone().cross(fore);
      const bearing=radial.clone().applyQuaternion(radiusRotation);
      let twist=Math.atan2(bearing.dot(around),bearing.dot(fore));
      if(!live)twist+=Math.round((turns[frame]-twist)/(2*Math.PI))*2*Math.PI;
      const point=new THREE.Vector3();
      data.stations.forEach((t,r)=>{
        const center=wrist.clone().lerp(elbow,t);
        for(let c=0;c<=cols;c++){
          const a=data.sign*2*Math.PI*c/cols+twist*(.9-.8*t);
          const radius=radii[(frame*rows+r)*cols+c%cols]*data.resolutionMm+1.4;
          point.copy(center).addScaledVector(fore,radius*Math.cos(a)).addScaledVector(around,radius*Math.sin(a));
          v.setXYZ(r*(cols+1)+c,point.x,point.y,point.z);
        }
      });
      v.needsUpdate=true;g.computeBoundingSphere();
    }
    return {surface,shell,update,
      contact(i){
        const [row,col]=data.pads[i],r=Math.floor(row),c=Math.floor(col);
        const a=r*(cols+1)+c,b=a+cols+1,u=row-r,vv=col-c;
        const tri=u+vv<=1?[a,a+1,b]:[b+1,b,a+1];
        const pts=tri.map(k=>new THREE.Vector3().fromBufferAttribute(v,k));
        const pos=pts[0].clone().multiplyScalar(Math.abs(1-u-vv))
          .addScaledVector(pts[1],u+vv<=1?vv:1-vv)
          .addScaledVector(pts[2],u+vv<=1?u:1-u);
        const normal=new THREE.Triangle(...pts).getNormal(new THREE.Vector3()).multiplyScalar(data.sign);
        return {pos,normal};
      },
      lookup(uv){
        const dx=coords.map(([x,y])=>{
          const d=Math.abs(uv.x*w-x);
          return Math.hypot(Math.min(d,w-d)/w*214,(uv.y*h-y)/h*data.sizeMm);
        });
        const best=Math.min(...dx);
        return best<15?dx.indexOf(best):-1;
      },
      paint(values,lo,hi,sel,dots,opacity){
        shell.visible=surface.visible=opacity>0;surface.material.opacity=opacity;
        if(!surface.visible)return;
        field(pixels,values,lo,hi,sel,dots);texture.needsUpdate=true;
      }};
  }
  return {flat,sleeve,kernel,shade};
})();
