# JPEG baseline decoder — emitted verbatim into module.js as JS source.
# Compact implementation: sequential DCT, 8-bit, Huffman, 4:4:4 + 4:2:0.
# The JS function signature: _jpeg(u8bytes) -> {data:Uint8ClampedArray,w,h}
# where data is RGBA, ready for THREE.DataTexture.

JPEG_DECODER_JS = r"""
// ---- minimal baseline JPEG decoder (sequential DCT, Huffman) ----
function _jpeg(src){
  let p=0;
  let bitbuf=0,bitcnt=0;
  const COST=new Float64Array(64);
  for(let u=0;u<8;u++)for(let x=0;x<8;x++)COST[u*8+x]=Math.cos((2*x+1)*u*Math.PI/16)*(u?1:0.7071068);
  function u16(){const v=(src[p]<<8)|src[p+1];p+=2;return v;}
  function mkr(m){if(src[p]!==0xFF)throw'no marker';p++;const v=src[p++];while(v===0xFF)v=src[p++];return v;}
  if(mkr()!==0xD8)throw'not jpeg';
  const Q=[],HT={},FR={};
  let S=[],prec=8,W=0,H=0,restart=0;
  // Huffman table storage: HT[id] = {mincode,maxcode,valptr,vals,huffval,look}
  while(true){
    let m=mkr();
    if(m===0xD9)break;
    if(m===0xDA){ // SOS
      u16();const ns=src[p++];
      const order=[];
      for(let i=0;i<ns;i++){const cid=src[p++];const t=src[p++];
        const c=S.find(x=>x.id===cid);c.td=t>>4;c.ta=t&15;order.push(c);}
      S=order;
      p+=3;
      return scan();
    }
    const len=u16();
    const end=p+len-2;
    if(m===0xDB){ // DQT
      while(p<end){const t=src[p++];const q=new Uint16Array(64);for(let i=0;i<64;i++)q[Z[i]]=(t>>4)?u16():src[p++];Q[t&15]=q;}
    }else if(m===0xC4){ // DHT
      while(p<end){const tc_th=src[p++];const cnt=new Uint8Array(16);let tot=0;
        for(let i=0;i<16;i++){cnt[i]=src[p++];tot+=cnt[i];}
        const vals=new Uint8Array(tot);for(let i=0;i<tot;i++)vals[i]=src[p++];
        HT[tc_th]=buildHT(cnt,vals);}
    }else if(m===0xC0||m===0xC2){ // SOF0/SOF2 (baseline only path supports C0)
      prec=src[p++];H=u16();W=u16();const nf=src[p++];
      for(let i=0;i<nf;i++){const c=src[p++];const s=src[p++];const t=src[p++];
        S.push({id:c,h:s>>4,v:s&15,tq:t,blocks:[]});}
    }else if(m===0xDD){ // DRI
      restart=u16();
    }
    p=end;
  }
  throw'no scan';
  function buildHT(cnt,vals){
    const huffcode=[];const huffsize=[];let k=0;
    for(let i=0;i<16;i++)for(let j=0;j<cnt[i];j++)huffsize[k++]=i+1;
    // canonical codes
    const codes=new Uint32Array(k);let code=0,si=huffsize[0],idx=0;
    for(let i=0;i<k;i++){while(huffsize[i]>si){code<<=1;si++;}codes[i]=code;code++;}
    // fast lookup: map from (len,code) -> symbol via object keyed by len*65536+code
    const look={};for(let i=0;i<k;i++)look[huffsize[i]*65536+codes[i]]=vals[i];
    return{look:look,maxlen:Math.max.apply(null,huffsize.concat([0]))};
  }
  function nbit(){ // next bit
    if(bitcnt===0){
      let b=src[p++];
      if(b===0xFF){const b2=src[p];if(b2===0x00){p++;}else{p--;return -1;}}
      bitbuf=b;bitcnt=8;
    }
    bitcnt--;return(bitbuf>>bitcnt)&1;
  }
  function huffdec(ht){
    let code=0,len=0;
    while(len<16){const b=nbit();if(b<0)return -1;code=(code<<1)|b;len++;
      const s=ht.look[len*65536+code];if(s!==undefined)return s;}
    return -1;
  }
  function exten(v,t){if(t===0)return 0;return v<(1<<(t-1))?v-(1<<t)+1:v;}
  function idct(b,out,off,stride){
    // exact separable IDCT (rows then columns); b = dequantized coeffs
    const C=new Float64Array(64);
    for(let i=0;i<8;i++){
      for(let j=0;j<8;j++){
        let a=0;
        for(let u=0;u<8;u++)a+=b[i*8+u]*COST[u*8+j];
        C[i*8+j]=a*0.5;
      }
    }
    for(let j=0;j<8;j++){
      for(let i=0;i<8;i++){
        let a=0;
        for(let v=0;v<8;v++)a+=C[v*8+j]*COST[v*8+i];
        out[off+i*stride+j]=a*0.5+128;
      }
    }
  }
  function scan(){
    const wM=Math.ceil(W/16),hM=Math.ceil(H/16); // max sampling 2x2 assumption
    // per-component geometry
    let hmax=1,vmax=1;
    for(const c of S){hmax=Math.max(hmax,c.h);vmax=Math.max(vmax,c.v);}
    const mcusx=Math.ceil(W/(8*hmax)),mcusy=Math.ceil(H/(8*vmax));
    for(const c of S){
      c.bw=Math.ceil(W*c.h/hmax/8);c.bh=Math.ceil(H*c.v/vmax/8);
      c.buf=new Float64Array(c.bw*8*c.bh*8);
      c.huffd=HT[c.td];c.huffa=HT[16+c.ta];
      c.dc=0;
    }
    const zbuf=new Int32Array(64),dqt=new Float64Array(64);
    let ri=restart;
    for(let my=0;my<mcusy;my++)for(let mx=0;mx<mcusx;mx++){
      if(ri&&((my*mcusx+mx)%ri===0)&&(my*mcusx+mx)>0){
        bitcnt=0;for(const c of S)c.dc=0;
        // align to byte then skip RST marker
        if(bitcnt===0){} // bits already drained
        if(src[p]===0xFF)p+=2;
      }
      for(const c of S){
        for(let v=0;v<c.v;v++)for(let h=0;h<c.h;h++){
          // DC
          const t=huffdec(c.huffd);let diff=0;
          if(t>0){let vv=0;for(let i=0;i<t;i++)vv=(vv<<1)|nbit();diff=exten(vv,t);}
          c.dc+=diff;zbuf.fill(0);zbuf[0]=c.dc;
          // AC
          let k=1;
          while(k<64){
            const rs=huffdec(c.huffa);if(rs<0)break;
            const r=rs>>4,s=rs&15;
            if(s===0){if(r===15){k+=16;continue;}break;}
            k+=r;let vv=0;for(let i=0;i<s;i++)vv=(vv<<1)|nbit();
            if(k<64)zbuf[Z[k]]=exten(vv,s);k++;
          }
          const q=c.tq;for(let i=0;i<64;i++)dqt[i]=zbuf[i]*Q[q][i];
          const bx=mx*c.h+h,by=my*c.v+v;
          idct(dqt,c.buf,by*c.bw*64+bx*8,c.bw*8);
        }
      }
    }
    // upsample+compose
    const out=new Uint8ClampedArray(W*H*4);
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      const o=(y*W+x)*4;let rgb=null;
      if(S.length===1){
        const c=S[0];const v=c.buf[Math.floor(y*c.v/vmax)*c.bw*8+Math.floor(x*c.h/hmax)];
        out[o]=out[o+1]=out[o+2]=Math.max(0,Math.min(255,v));
      }else{
        const yc=S[0],cb=S[1],cr=S[2];
        const yy=yc.buf[Math.floor(y*yc.v/vmax)*yc.bw*8+Math.floor(x*yc.h/hmax)];
        const cbb=cb.buf[Math.floor(y*cb.v/vmax)*cb.bw*8+Math.floor(x*cb.h/hmax)];
        const crr=cr.buf[Math.floor(y*cr.v/vmax)*cr.bw*8+Math.floor(x*cr.h/hmax)];
        out[o  ]=Math.max(0,Math.min(255,yy+1.402*(crr-128)));
        out[o+1]=Math.max(0,Math.min(255,yy-0.344136*(cbb-128)-0.714136*(crr-128)));
        out[o+2]=Math.max(0,Math.min(255,yy+1.772*(cbb-128)));
      }
      out[o+3]=255;
    }
    return{data:out,w:W,h:H};
  }
}
const Z=[0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];
"""
