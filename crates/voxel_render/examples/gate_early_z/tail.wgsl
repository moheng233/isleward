// binding 4 的原 face-mask 前缀不变；仅在确实读取一个尾表的模式追加这两个连续数组。
fn ez_pixel(pos:vec2f)->u32 { let p=vec2u(pos); return p.y*f.screen.x+p.x; }
fn ez_depth(i:u32)->u32 {
    return face_aux[arrayLength(&face_aux)-2u*f.screen.x*f.screen.y+i];
}
fn ez_winner(i:u32)->u32 {
    return face_aux[arrayLength(&face_aux)-f.screen.x*f.screen.y+i];
}

