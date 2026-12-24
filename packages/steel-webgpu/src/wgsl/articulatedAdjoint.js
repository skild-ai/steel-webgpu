// All rotations are left tangents in the joint parent frame. Differentiate the
// discrete inverse-dynamics residual contracted against H^-T times the endpoint
// velocity cotangent. No directional differencing or forward re-simulation.
export const ARTICULATED_ADJOINT = /* wgsl */ `
fn tf3(o: u32) -> vec3f { return vec3f(tapeF[o], tapeF[o+1u], tapeF[o+2u]); }
fn bar3(o: u32) -> vec3f { return vec3f(adjointF[o], adjointF[o+1u], adjointF[o+2u]); }
fn put_bar(o: u32, v: vec3f) {
  adjointF[o] = v.x; adjointF[o+1u] = v.y; adjointF[o+2u] = v.z;
}
fn gap_pull(b: u32, r: vec3f, f: vec3f) {
  let o = ADJ_OFF_BODY_Q + 6u*b;
  put_bar(o, bar3(o)+f);
  put_bar(o+3u, bar3(o+3u)+cross(r,f));
}

// pullback of normalize([h*omega/2, 1]) * q (the forward Euler integrator)
fn rotation_pull(qo: u32, vo: u32, omega: vec3f, damping: f32) {
  let x = 0.5 * tapeCtrl.dt * omega;
  let u = bar3(qo);
  put_bar(qo, qrot(normalize(vec4f(-x, 1.0)), u));
  put_bar(vo, damping * bar3(vo) + tapeCtrl.dt * (u - cross(x,u)) / (1.0 + dot(x,x)));
}

@compute @workgroup_size(64)
fn backward_integrate_body(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= NB || body_kind(i32(b)) != 1u) { return; }
  let q = ADJ_OFF_BODY_Q + 6u*b;
  let v = ADJ_OFF_WRENCH + 6u*b;
  let h = tapeCtrl.dt;
  put_bar(v, bar3(v) + h * bar3(q));
  // Body pose seeds are for the origin. The velocity integrator advances COM.
  let bo = tape_body_offset(tapeCtrl.step_index,b);
  let offset = qrot(vec4f(tf3(bo+3u),tapeF[bo+6u]),body_com_local(i32(b)));
  put_bar(q+3u,bar3(q+3u)-cross(offset,bar3(q)));
  let k = select(1.0 - h * body_limits(i32(b)).x,1.0,(body_flags(i32(b))&1u)!=0u);
  rotation_pull(q+3u, v+3u, tf3(tape_body_offset(tapeCtrl.step_index,b)+10u)/k, k);
}

fn gyro_inverse(m: mat3x3f) -> mat3x3f {
  let r = cross(m[1],m[2]);
  return transpose(mat3x3f(r,cross(m[2],m[0]),cross(m[0],m[1]))) * (1.0/dot(m[0],r));
}

// Differentiate the same Cayley microsteps and convergence test as the
// free-body solver. The microstep count is locally constant.
struct Spin { w: vec3f, J: mat3x3f };
fn spin_tangent(I: mat3x3f, u0: vec3f, dt: f32) -> Spin {
  var w = u0;
  var J = mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
  if (all(w==vec3f(0)) || (I[0][0]==I[1][1] && I[1][1]==I[2][2] && I[0][1]==0 && I[0][2]==0 && I[1][2]==0)) {
    return Spin(w,J);
  }
  let a = I * (1.0 / max(I[0][0],max(I[1][1],I[2][2])));
  let inv = gyro_inverse(a);
  let speed = sqrt(max(dot(w,a*w)*(inv[0][0]+inv[1][1]+inv[2][2]),0.0));
  let n = u32(clamp(ceil(2.0*abs(dt)*speed),1.0,32.0));
  let h = dt/f32(n);
  for(var m=0u;m<n;m++){
    let u = w;
    let Du = J;
    let energy = dot(u,a*u);
    for(var it=0u;it<8u;it++){
      let S = (0.5*h)*skew3(a*(0.5*(u+w)));
      let A = gyro_inverse(a-S);
      let c = A*((a+S)*u);
      J = A*((a+S)*Du - (0.25*h)*skew3(c+u)*a*(Du+J));
      let d = c-w;
      w = c;
      if(dot(d,a*d)<=1e-12*energy){break;}
    }
  }
  return Spin(w,J);
}

@compute @workgroup_size(64)
fn backward_dynamics_body(@builtin(global_invocation_id) gid: vec3u) {
  let b=gid.x;
  if(b>=NB){return;}
  let i=i32(b);
  let vo=ADJ_OFF_WRENCH+6u*b;
  if(body_kind(i)==2u){
    put_bar(vo,vec3f(0));put_bar(vo+3u,vec3f(0));return;
  }
  if(body_kind(i)!=1u){return;}
  let step=tapeCtrl.step_index;
  let bo=tape_body_offset(step,b);
  let po=ADJ_OFF_BODY_Q+6u*b;
  let R=qmat(vec4f(tf3(bo+20u),tapeF[bo+23u]));
  let h=tapeCtrl.dt;
  var rot=bar3(po+3u)+cross(R*body_com_local(i),bar3(po));
  if ((body_flags(i)&1u)==0u){
    let Iinv=body_inv_inertia(i);
    let w0=tf3(bo+24u);
    let tau=tf3(bo+17u)*h;
    let spin=spin_tangent(body_inertia(i),transpose(R)*w0+Iinv*(transpose(R)*tau),h);
    let wb=bar3(vo+3u);
    let ubar=transpose(spin.J)*(transpose(R)*wb);
    let prev=R*ubar;
    rot += cross(R*spin.w,wb) + cross(prev,w0) + cross(R*(Iinv*ubar),tau);
    let impulseBar=R*(Iinv*(transpose(R)*wb));
    let w1=tf3(bo+10u)/(1.0-h*body_limits(i).x);
    var tauC=vec3f(0.0);
    let rowsN=min(tapeU[tape_step_ubase(step)],TAPE_MAX_ROWS);
    for(var row=0u;row<rowsN;row++){
      let ui=tape_row_uoffset(step,row);
      let side=select(0u,1u,tapeU[ui+1u]==b+1u);
      if(tapeU[ui+side]!=b+1u){continue;}
      let fi=tape_row_foffset(step,row);
      let dir=select(-1.0,1.0,side==1u)*tf3(fi);
      let r=tf3(fi+4u+4u*side);
      let f=tapeF[fi+11u]*dir;
      if (tapeF[fi+15u]>0.5) { tauC+=f; continue; }
      tauC+=cross(r,f);
      let sb=adjointF[adj_row_offset(row)+1u];
      rot+=cross(tf3(fi+16u+3u*side),cross(f,impulseBar)+sb*cross(dir,w1));
    }
    rot+=cross(R*(Iinv*(transpose(R)*tauC)),wb)+cross(impulseBar,tauC);
    put_bar(vo+3u,prev);
  }
  put_bar(po+3u,rot);
}

fn angular_decay(l: u32) -> f32 {
  return select(1.0, 1.0 - body_limits(link_body(l)).x * tapeCtrl.dt, link_parent(l) < 0 && link_type(l) == JT_FREE);
}
fn end_rate(l: u32, j: u32) -> f32 {
  let x = tapeF[tape_dof_offset(tapeCtrl.step_index, link_dof(l)+j)+8u];
  return select(x, x / angular_decay(l), j >= 3u);
}

fn integrate_pullback(ai: vec4u, step: u32) {
  for (var i = 0u; i < ai.y; i++) {
    let l = ai.x + i;
    let b = u32(link_body(l));
    let t = link_type(l);
    let d = link_dof(l);
    let n = link_ndof(l);
    let rot = t == JT_BALL || t == JT_FREE || t == JT_DISTANCE;
    let scalar = select(n, n - 3u, rot);
    // Body outputs live at the updated configuration. Reconstruct the endpoint
    // joint frame from the taped child pose, including its joint attachment.
    let bo = tape_body_offset(step,b);
    let qb = vec4f(tf3(bo+3u),tapeF[bo+6u]);
    let origin = tf3(bo) - qrot(qb,body_com_local(i32(b)));
    let pivot = origin + qrot(qb,statF[SF_LINK + 6u*l + 3u].xyz);
    let po = ADJ_OFF_BODY_Q + 6u*b;
    let vo = ADJ_OFF_WRENCH + 6u*b;
    let fq = bar3(po); let tq = bar3(po+3u);
    let fv = bar3(vo); let tv = bar3(vo+3u);
    if (any(fq != vec3f(0)) || any(tq != vec3f(0)) || any(fv != vec3f(0)) || any(tv != vec3f(0))) {
      var ancestor = i32(l);
      while (ancestor >= 0) {
        let k = u32(ancestor);
        let ko = tape_body_offset(step,u32(link_body(k)));
        let qk = vec4f(tf3(ko+3u),tapeF[ko+6u]);
        let pk = tf3(ko) + qrot(qk, statF[SF_LINK+6u*k+3u].xyz-body_com_local(link_body(k)));
        var delta = vec4f(0,0,0,1);
        let par = link_parent(k);
        if (par >= 0) {
          let pp = tape_body_offset(step,u32(link_body(u32(par))));
          delta = qmul(vec4f(tf3(pp+3u),tapeF[pp+6u]), qconj(link_rot(u32(par))));
        }
        for (var j=0u; j<link_ndof(k); j++) {
          let s = ldS(k,j);
          let axis = qrot(delta,s.a);
          // Each intrinsic D6 rotation transports subsequent axes. Apply the
          // increment in the already-updated frame, in forward joint order.
          if (link_type(k)==JT_D6 && dot(axis,axis)>0.5) {
            delta=qmul(qaxis(axis,tapeCtrl.dt*end_rate(k,j)),delta);
          }
          let shift = select(vec3f(0.0),qrot(delta,s.l),dot(s.a,s.a)<0.5);
          let di = link_dof(k)+j;
          adjointF[ADJ_OFF_DQ+di] += dot(fq,shift+cross(axis,origin-pk))+dot(tq,axis);

        }
        ancestor = par;
      }
      put_bar(po,vec3f(0)); put_bar(po+3u,vec3f(0));

    }
  }
  for (var i = 0u; i < ai.y; i++) {
    let l = ai.x+i;
    let t = link_type(l);
    let d = link_dof(l);
    let n = link_ndof(l);
    let rot = t == JT_BALL || t == JT_FREE || t == JT_DISTANCE;
    let scalar = select(n, n - 3u, rot);
    for (var j=0u; j<scalar; j++) {
      adjointF[ADJ_OFF_DQD+d+j] += tapeCtrl.dt * adjointF[ADJ_OFF_DQ+d+j];
    }
    if (rot) {
      let w = vec3f(end_rate(l,scalar),end_rate(l,scalar+1u),end_rate(l,scalar+2u));
      rotation_pull(ADJ_OFF_DQ+d+scalar, ADJ_OFF_DQD+d+scalar, w, angular_decay(l));
    }
  }
  // State.bodyQd contains the solved twist BEFORE the final FK pose update.
  // Pull it through J(q0), avoiding the extra integration term for q1.
  for (var i=0u;i<ai.y;i++) {
    let l=ai.x+i;
    let vo=ADJ_OFF_WRENCH+6u*u32(link_body(l));
    let seed=SV(bar3(vo+3u),bar3(vo));
    if(all(seed.a==vec3f(0)) && all(seed.l==vec3f(0))){continue;}
    var ancestor=i32(l);
    while(ancestor>=0){
      let k=u32(ancestor);
      let r=ld3(lo(l)+L_COM)-ld3(lo(k)+L_COM);
      for(var j=0u;j<link_ndof(k);j++){
        adjointF[ADJ_OFF_DQD+link_dof(k)+j]+=sdot(seed,mshift(ldS(k,j),r));
      }
      ancestor=link_parent(k);
    }
  }
}

// One invocation per row and tree. Different contact points on different links
// are coupled even when they share neither body index.
@compute @workgroup_size(32)
fn backward_tree_rows(@builtin(global_invocation_id) gid: vec3u) {
  let step = tapeCtrl.step_index;
  let row = gid.x;
  if (row >= min(tapeU[tape_step_ubase(step)], TAPE_MAX_ROWS)) { return; }
  let a = gid.y;
  let ai = art_info(a);
  let ui = tape_row_uoffset(step,row);
  let fi = tape_row_foffset(step,row);
  var j: array<f32,NDA>; var y: array<f32,NDA>;
  var involved = false;
  if ((tapeU[ui+2u] >> 16u) != 0u) {
    let rType = tapeU[ui+2u] & 0xffffu;
    if (rType == TAPE_ROW_DOF_LIM || rType == TAPE_ROW_DOF_VLIM || rType == TAPE_ROW_DOF_FRIC) {
      let d = tapeU[ui+3u];
      if (d >= ai.z && d < ai.z + ai.w) {
        j[d - ai.z] = tapeF[fi + 0u];
        if (rType == TAPE_ROW_DOF_LIM && link_type(u32(dof_limit(d).w)) == JT_DISTANCE) {
          j[d + 1u - ai.z] = tapeF[fi + 1u];
          j[d + 2u - ai.z] = tapeF[fi + 2u];
        }
        involved = true;
      }
    } else if (rType == TAPE_ROW_MIMIC) {
      let M0 = statF[SF_MIMIC + tapeU[ui+3u] * 2u];
      if (u32(M0.x) == a) {
        j[u32(M0.y)] = 1.0;
        j[u32(M0.z)] -= M0.w;
        involved = true;
      }
    } else {
      for (var side=0u; side<2u; side++) {
        let b = i32(tapeU[ui+side])-1;
        if (b < 0 || body_kind(b)!=2u || body_art(b)!=i32(a)) { continue; }
        var li = body_link(b);
        if (li < 0) { continue; }
        involved = true;
        let p = ld3(lo(u32(li))+L_COM) + tf3(fi+4u+4u*side);
        let dir = select(-1.0,1.0,side==1u)*tf3(fi);
        while (li>=0) {
          let l = u32(li);
          for (var c=0u; c<link_ndof(l); c++) {
            let s = mshift(ldS(l,c),p-ld3(lo(l)+L_COM));
            j[link_dof(l)+c-ai.z] += dot(dir,select(s.l,s.a,tapeF[fi+15u]>0.5));
          }
          li = link_parent(l);
        }
      }
    }
  }
  if (involved) { art_solve_gen(a,&j,&y); }
  for (var i=0u; i<ai.w; i++) {
    adjointF[ADJ_OFF_J+row*ND+ai.z+i] = j[i];
    adjointF[ADJ_OFF_Y+row*ND+ai.z+i] = y[i];
  }
}

// The acceleration below is multiplied by dt. W is the virtual twist induced
// by the solved adjoint. Z is the post-constraint twist at the pre-step pose.
struct Jet {
  pose: SV, dv: SV, av: SV, da: SV, va: SV, w: SV, dw: SV, z: SV, dz: SV
};
fn dmshift(v: SV, dv: SV, r: vec3f, dr: vec3f) -> SV {
  let m = mshift(dv,r);
  return SV(m.a, m.l + cross(v.a,dr));
}
fn d_inertia(I: mat3x3f, axis: vec3f, w: vec3f) -> vec3f {
  return cross(axis,I*w)-I*cross(axis,w);
}

// One lane per input tangent. The implicit solve already accounts for M dv0.
// Differentiate mass, gravity, gyroscopic torque, Coriolis bias, lever arms,
// contact gap and both occurrences of the contact Jacobian at fixed v1.
@compute @workgroup_size(32)
fn backward_tree_tangent(@builtin(global_invocation_id) gid: vec3u) {
  let d = gid.x;
  if (d >= ND) { return; }
  let dl = u32(dof_limit(d).w);
  let ai = art_info(u32(body_art(link_body(dl))));
  let step = tapeCtrl.step_index;
  let dt = tapeCtrl.dt;
  let nRows = min(tapeU[tape_step_ubase(step)], TAPE_MAX_ROWS);
  var jets: array<Jet,MAXLP>;
  var dq = 0.0; var dv = 0.0;
  for (var k=0u; k<ai.y; k++) {
    let l = ai.x+k;
    let b = u32(link_body(l));
    let L = lo(l);
    let par = link_parent(l);
    var u: Jet;
    var vp = sv0();
    var dp = sv0();
    var dvr = sv0();
    u.av.l = -dt * P.gravity.xyz;
    if (par >= 0) {
      let p = jets[u32(par)-ai.x];
      let r = link_r(l);
      dp = mshift(p.pose,r);
      let parentV = ldsv(lo(u32(par))+L_V);
      vp = mshift(parentV,r);
      u.pose = dp;
      u.dv = mshift(p.dv,r);
      u.va = mshift(p.va,r);
      u.w = mshift(p.w,r);
      u.z = mshift(p.z,r);
      u.av = mshift(p.av,r);
      let dr = dp.l - p.pose.l + select(vec3f(0),ldS(dl,d-link_dof(dl)).l, dl==l);
      dvr = dmshift(parentV,p.dv,r,dr);
      u.dv = dvr;
      u.da = dmshift(p.av,p.da,r,dr);
      u.dw = dmshift(p.w,p.dw,r,dr);
      u.dz = dmshift(p.z,p.dz,r,dr);
    }
    var own = sv0();
    if (l == dl) { own = ldS(l,d-link_dof(l)); }
    u.pose = sadd(dp,own);
    let rot = u.pose.a;
    let jt = link_type(l);
    let nlin = select(u32(statF[SF_LINK+6u*l+5u].w),3u,jt==JT_FREE||jt==JT_DISTANCE);
    let rf = ld3(L+L_JR);
    var sq = sv0(); var dsq = sv0();
    var vo = vec3f(0.0); var dvo = vec3f(0.0);
    var jacc = vec3f(0.0); var djacc = vec3f(0.0); var vjacc = vec3f(0.0);
    var ownLin = vec3f(0.0);
    for (var j=0u; j<link_ndof(l); j++) {
      let i = link_dof(l)+j;
      let s = ldS(l,j);
      let isRot = dot(s.a,s.a)>0.5;
      let transport = jt == JT_D6 && i>d;
      let da = cross(select(dp.a,rot,transport),s.a);
      var ds = SV(da,cross(dp.a,s.l));
      if (isRot) { ds.l = cross(da,rf) + cross(s.a,cross(rot,rf)); }
      let rate = art[A_QD+i];
      let post = end_rate(l,j);
      let wi = adjointF[ADJ_OFF_SCRATCH+i];
      if (jt == JT_D6 && isRot) {
        jacc += cross(sq.a,s.a)*rate;
        djacc += (cross(dsq.a,s.a)+cross(sq.a,da))*rate;
        vjacc += cross(ownLin,s.a)*rate + select(vec3f(0),cross(sq.a,s.a),i==d);
        if (i==d) { ownLin = s.a; }
      }
      if (!isRot) { vo += s.l*rate; dvo += ds.l*rate; }
      sq = sadd(sq,sscale(s,rate));
      dsq = sadd(dsq,sscale(ds,rate));
      u.av = sadd(u.av,sscale(s,post-rate));
      u.da = sadd(u.da,sscale(ds,post-rate));
      u.w = sadd(u.w,sscale(s,wi)); u.dw = sadd(u.dw,sscale(ds,wi));
      u.z = sadd(u.z,sscale(s,post)); u.dz = sadd(u.dz,sscale(ds,post));
    }
    let v = sadd(vp,sq);
    u.dv = sadd(u.dv,dsq);
    var dc = sadd(crm(dvr,sq),crm(vp,dsq));
    var vc = sadd(crm(dp,sq),crm(vp,own));
    if (jt == JT_D6 || jt == JT_FREE || jt == JT_DISTANCE) {
      let vlin = select(vec3f(0),own.l,l==dl && d<link_dof(l)+nlin);
      dc = sadd(dc,SV(djacc,cross(djacc,rf)+cross(jacc,cross(rot,rf))-cross(dsq.a,vo)-cross(sq.a,dvo)));
      vc = sadd(vc,SV(vjacc,cross(vjacc,rf)-cross(own.a,vo)-cross(sq.a,vlin)));
    }
    u.av = sadd(u.av,sscale(ldsv(L+L_C),dt));
    u.da = sadd(u.da,sscale(dc,dt));
    u.va = sadd(u.va,sscale(vc,dt));
    jets[k] = u;
    let R = qmat(link_rot(l));
    let I = R * body_inertia(i32(b)) * transpose(R);
    let m = body_mass(i32(b));
    let mv = SV(I*v.a,m*v.l);
    let dmv = SV(I*u.dv.a+d_inertia(I,rot,v.a),m*u.dv.l);
    let bo = tape_body_offset(step,b);
    let ext = SV(tf3(bo+17u),tf3(bo+14u)-select(vec3f(0),m*P.gravity.xyz,(body_flags(i32(b))&2u)!=0u));
    let f = sadd(SV(I*u.av.a,m*u.av.l),sscale(ssub(crf(v,mv),ext),dt));
    let df = sadd(SV(I*u.da.a+d_inertia(I,rot,u.av.a),m*u.da.l),sscale(sadd(crf(u.dv,mv),crf(v,dmv)),dt));
    let vf = sadd(SV(I*u.va.a,m*u.va.l),sscale(sadd(crf(u.pose,mv),crf(v,SV(I*rot,m*u.pose.l))),dt));
    let seed=ADJ_OFF_WRENCH+6u*b;
    dq += sdot(SV(bar3(seed+3u),bar3(seed)),u.dz);
    dq -= sdot(u.dw,f) + sdot(u.w,df);
    dv -= sdot(u.w,vf);
    for (var row=0u; row<nRows; row++) {
      let ui = tape_row_uoffset(step,row);
      let side = select(0u,1u,tapeU[ui+1u]==b+1u);
      if (tapeU[ui+side]!=b+1u || (tapeU[ui+2u] >> 16u)==0u) { continue; }
      if ((tapeU[ui+2u] & 0xffffu)==TAPE_ROW_LOOP_SLIDE) { continue; }
      let fi = tape_row_foffset(step,row);
      let dir = select(-1.0,1.0,side==1u)*tf3(fi);
      let r = tf3(fi+4u+4u*side);
      let arm = tf3(fi+16u+3u*side);
      let dr = cross(rot,arm);
      let sb = adjointF[adj_row_offset(row)+1u];
      if (tapeF[fi+15u]>0.5) {
        dq += dot(dir,tapeF[fi+11u]*u.dw.a + sb*(u.dz.a + tapeF[fi+14u]*u.pose.a));
        continue;
      }
      dq += tapeF[fi+11u]*dot(dir,dmshift(u.w,u.dw,r,dr).l);
      dq += sb*dot(dir,dmshift(u.z,u.dz,r,dr).l + tapeF[fi+14u]*mshift(u.pose,arm).l);
    }
  }
  // Rows whose direction turns with the configuration: loop axes carried by the
  // parent link, and the radial limit of a distance joint.
  for (var row=0u; row<nRows; row++) {
    let ui = tape_row_uoffset(step,row);
    let rType = tapeU[ui+2u] & 0xffffu;
    if ((tapeU[ui+2u] >> 16u)==0u) { continue; }
    let fi = tape_row_foffset(step,row);
    let dir = tf3(fi);
    let lam = tapeF[fi+11u];
    let sb = adjointF[adj_row_offset(row)+1u];
    if (rType==TAPE_ROW_DOF_LIM) {
      let d0 = link_dof(dl);
      if (link_type(dl)!=JT_DISTANCE || tapeU[ui+3u]!=d0 || d>=d0+3u || abs(tapeF[fi+4u])<=1e-7) { continue; }
      var axis = vec3f(0.0); axis[d-d0] = 1.0;
      let turn = (axis - dir*dir[d-d0]) / tapeF[fi+4u];
      for (var c=0u; c<3u; c++) {
        dq += turn[c]*(lam*adjointF[ADJ_OFF_SCRATCH+d0+c] + sb*end_rate(dl,c));
      }
      continue;
    }
    if (rType!=TAPE_ROW_LOOP_SLIDE && rType!=TAPE_ROW_LOOP_HINGE) { continue; }
    let lb = u32(body_link(i32(tapeU[ui+1u])-1));
    if (lb < ai.x || lb >= ai.x+ai.y) { continue; }
    let B = jets[lb-ai.x];
    var A: Jet;
    if (tapeU[ui]!=0u) { A = jets[u32(body_link(i32(tapeU[ui])-1))-ai.x]; }
    let ddir = cross(A.pose.a,dir);
    if (rType==TAPE_ROW_LOOP_HINGE) {
      dq += dot(ddir,lam*(B.w.a-A.w.a) + sb*(B.z.a-A.z.a));
      continue;
    }
    let rA = tf3(fi+4u); let rB = tf3(fi+8u);
    let dpA = mshift(A.pose,tf3(fi+16u)).l;
    let dpB = mshift(B.pose,tf3(fi+19u)).l;
    let dpm = 0.5*(dpA+dpB);
    let drA = select(vec3f(0.0),dpm-A.pose.l,tapeU[ui]!=0u);
    let drB = dpm-B.pose.l;
    dq += lam*(dot(ddir,mshift(B.w,rB).l-mshift(A.w,rA).l)
      + dot(dir,dmshift(B.w,B.dw,rB,drB).l-dmshift(A.w,A.dw,rA,drA).l));
    dq += sb*(dot(ddir,mshift(B.z,rB).l-mshift(A.z,rA).l)
      + dot(dir,dmshift(B.z,B.dz,rB,drB).l-dmshift(A.z,A.dz,rA,drA).l)
      + tapeF[fi+14u]*(dot(ddir,2.0*(tf3(fi+19u)-rB)) + dot(dir,dpB-dpA)));
  }
  adjointF[ADJ_OFF_DQ+d] += dq;
  adjointF[ADJ_OFF_DQD+d] += dv;
}
`;
