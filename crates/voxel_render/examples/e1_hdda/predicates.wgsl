// Exact sign(a*b-c*d) for *finite binary32 operands*. Usually strict, separately
// rounded products already determine order (monotonic rounding). Equal bins, even
// overflow/underflow, use 24x24 -> 48 integer mantissa bits; no f64/int64/epsilon.
// vec2: normalized leading bit at 23, exponent in biased units (may be negative).
fn significand(x:u32)->vec2i {
    let e=i32(x>>23u);var m=x&0x7fffffu;
    if e!=0 {return vec2i(i32(m|0x800000u),e);}
    let shift=countLeadingZeros(m)-8u;return vec2i(i32(m<<shift),1-i32(shift));
}
struct Product { e:i32, hi:u32, lo:u32 };
fn exact_product(a:u32,b:u32)->Product {
    let sa=significand(a);let sb=significand(b);let x=u32(sa.x);let y=u32(sb.x);
    let xl=x&65535u;let yl=y&65535u;let xh=x>>16u;let yh=y>>16u;
    let ll=xl*yl;let mid=xh*yl+yh*xl;var lo=ll+(mid<<16u);
    var hi=xh*yh+(mid>>16u)+u32(lo<ll);var exp=sa.y+sb.y;
    if hi<0x8000u {hi=(hi<<1u)|(lo>>31u);lo<<=1u;exp--;}
    return Product(exp,hi,lo);
}
fn product_sign(a:f32,b:f32,c:f32,d:f32)->i32 {
    let x=bitcast<u32>(a);let y=bitcast<u32>(b);let z=bitcast<u32>(c);let w=bitcast<u32>(d);
    let ax=x&0x7fffffffu;let ay=y&0x7fffffffu;let az=z&0x7fffffffu;let aw=w&0x7fffffffu;
    let za=ax==0u||ay==0u;let zb=az==0u||aw==0u;
    let na=((x^y)>>31u)!=0u;let nb=((z^w)>>31u)!=0u;
    if za {return select(select(-1,1,nb),0,zb);} if zb||na!=nb {return select(1,-1,na);}
    let p=bitcast<u32>(a*b)&0x7fffffffu;let q=bitcast<u32>(c*d)&0x7fffffffu;
    var less=p<q;
    // A target may flush a *subnormal operand* before the multiply. A tiny input
    // times a large normal need not be tiny; distinct hardware bins then do not
    // prove order. Never use the floating filter for such an operand.
    if p==q || min(min(ax,ay),min(az,aw))<0x00800000u {
        if (ax==az&&ay==aw)||(ax==aw&&ay==az) {return 0;}
        let u=exact_product(ax,ay);let v=exact_product(az,aw);
        if u.e==v.e && u.hi==v.hi && u.lo==v.lo {return 0;}
        less=u.e<v.e || (u.e==v.e && (u.hi<v.hi || (u.hi==v.hi && u.lo<v.lo)));
    }
    return select(1,-1,less!=na);
}
// Continuous homogeneous coordinates use Kahan's difference of products. Exact
// ownership below is independent of the target's single-sided FMA contraction.
fn homogeneous(o:vec3f,den:f32,num:f32,d:vec3f)->vec3f {
    let b=d*num;return fma(o,vec3f(den),b)+fma(d,vec3f(num),-b);
}
fn side(o:f32,den:f32,num:f32,d:f32,rx:f32,ry:f32,nx:f32,ny:f32)->i32 {
    let s=product_sign(o,den,-num,d);if s!=0{return s;}
    let x=product_sign(rx,den,-nx,d);if x!=0{return x;}
    return product_sign(ry,den,-ny,d);
}
